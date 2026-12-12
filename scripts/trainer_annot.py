import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
import shutil
import os
from scripts.convert_to_gpu import gpu
from scripts.convert_to_gpu_and_tensor import gpu_t
from scripts.convert_to_gpu_scalar import gpu_ts, gpu_const
from scripts.convert_to_cpu import cpu
# One definition, imported by both this module and generate_credible_sets:
# two copies is how the memo-normalisation fix came to land in only one.
from scripts.ld_regularisation import regularize_ld
from scripts.device import rand_like_hostrng
import matplotlib.pyplot as plt
import pickle
import torch.nn.functional as F
from torch.func import functional_call
from torch.autograd import Variable
from tqdm.auto import tqdm
import scripts.generate_credible_sets as gen_cred
import pandas as pd
import time

matplotlib.use('Agg')



def save_object(obj, filename):
    with open(filename, 'wb') as output:  # Overwrites any existing file.
        pickle.dump(obj, output, 4)

def load_object(filename):
    with open(filename, 'rb') as input:  # Overwrites any existing file.
        obj = pickle.load(input)
    return obj

def calculate_pip(M,bp):
    """Calculate posterior inclusion probabilities.
    """
    pip = np.zeros(bp)
    tot = 0.0
    for k in M:
        val = float(np.asarray(M[k]).squeeze())
        tot += val
        for i in k:
            pip[i] += val

    if tot <= 0:
        return pip
    return np.squeeze(pip/tot)


def reformat_memo(memo, p0):
    """Exponentiate the log-Bayes-factors held in `memo`, in place.

    The offset MUST be the maximum log-BF, not the mean (the log-sum-exp
    trick). Subtracting the mean leaves every above-average configuration
    positive, so anything above mean + log(1e15) = mean + 34.54 saturated the
    clamp. On real loci the log-BFs span ~900 nats, so 27-53% of the memo hit
    the cap and became the IDENTICAL value - and because the offset is the
    mean, the saturated group is exactly the top half. calculate_pip then
    normalises a set of equal weights, which makes the PIP a count of visited
    configurations rather than a posterior: max PIP collapsed to ~1/n_configs
    (0.02-0.05 at p~8,600) and no PIP ever reached gamma_key, so no credible
    set was formed.

    Subtracting the max puts every weight in (0, 1], cannot saturate, and is
    algebraically identical because calculate_pip normalises by the total - any
    constant offset cancels in the ratio. The clamp is kept as an unreachable
    guard.
    """
    memo[tuple([])] = float(torch.sum(torch.log(1 - p0)).item())
    m0 = max(float(np.asarray(val).squeeze()) for val in memo.values())
    for key in memo:
        val = float(np.asarray(memo[key]).squeeze())
        memo[key] = float(np.exp(min(np.log(10**15), val - m0)))
    return m0

class _RegionRecompute(torch.autograd.Function):
    """y = net._chain(X), saving only X: the backward reruns the chain with a
    graph and takes the parameters' gradients from it. Same kernels on the
    same inputs, so bit-identical to the plain chain, but a region's
    activations live only inside its own backward. No gradient flows to X."""

    @staticmethod
    def forward(ctx, X, net, *params):
        ctx.net, ctx.params = net, params
        ctx.save_for_backward(X)
        with torch.no_grad():
            return net._chain(X)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        (X,) = ctx.saved_tensors
        params = ctx.params
        live = [i for i, p in enumerate(params) if p.requires_grad]
        grads = [None] * len(params)
        with torch.enable_grad():
            y = ctx.net._chain(X)
            g = torch.autograd.grad(y, [params[i] for i in live], grad_out,
                                    allow_unused=True)
        for i, gi in zip(live, g):
            grads[i] = gi
        return (None, None, *grads)


# Replay _RegionRecompute from CUDA graphs (_RegionGraphs); False disables.
REGION_GRAPHS = True


class _RegionGraphs:
    """One region's chain captured as two CUDA graphs: the forward, and the
    recompute-and-backward for a gradient held in `gout`. Replays read the
    live parameters (updated in place by the optimiser), so they match
    _RegionRecompute bit for bit without its launch cost. All regions share
    one memory pool; they replay one at a time."""

    _pools = {}

    def __init__(self, net, X, params):
        dev = X.device
        pool = _RegionGraphs._pools.get(dev)
        if pool is None:
            pool = _RegionGraphs._pools[dev] = torch.cuda.graph_pool_handle()
        # Capture through detached aliases (same storage) so the capture never
        # touches the parameters' own autograd nodes.
        alias = {m: {n: p.detach().requires_grad_(p.requires_grad)
                     for n, p in m.named_parameters()}
                 for m in net._chain_modules()}

        def chain(x):
            return net._chain(x, call=lambda m, h: functional_call(
                m, alias[m], (h,)))
        live = [a for m in net._chain_modules() for a in alias[m].values()
                if a.requires_grad]
        self.gout = torch.zeros((X.shape[0], 2), device=dev, dtype=X.dtype)
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):            # warm up off the main stream
            with torch.no_grad():
                chain(X)
            torch.autograd.grad(chain(X), live, self.gout, allow_unused=True)
        torch.cuda.current_stream(dev).wait_stream(side)
        self.fwd = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.fwd, pool=pool):
            self.out = chain(X)
        self.bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.bwd, pool=pool):
            self.grads = torch.autograd.grad(chain(X), live, self.gout,
                                             allow_unused=True)
        self.live = [i for i, p in enumerate(params) if p.requires_grad]
        self.key = self._key(X, params)

    @staticmethod
    def _key(X, params):
        return (X.data_ptr(), tuple(X.shape),
                tuple((p.data_ptr(), p.requires_grad) for p in params))


class _RegionGraphRecompute(torch.autograd.Function):
    """_RegionRecompute replayed from the region's _RegionGraphs."""

    @staticmethod
    def forward(ctx, X, g, *params):
        ctx.g, ctx.n = g, len(params)
        g.fwd.replay()
        return g.out.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        g = ctx.g
        g.gout.copy_(grad_out)
        g.bwd.replay()
        grads = [None] * ctx.n
        for i, gi in zip(g.live, g.grads):
            grads[i] = None if gi is None else gi.clone()
        return (None, None, *grads)


class network(nn.Module):
    def __init__(self,K,f_dim,n_l,A,x):
        """Initialization of the neural network.
        """
        super(network, self).__init__()


        self.softmax  = nn.Softmax(dim=1)
        self.imp      =[]
        self.sig = nn.Sigmoid()
        self.rel = nn.ReLU()
        self.tan = nn.Tanh()

        self.sig           = nn.Sigmoid()


        self.L1 = nn.Linear(f_dim[0], f_dim[1], bias=False)
        self.N1 = nn.LayerNorm(K)
        self.A1 = nn.Sequential(
            nn.ReLU(),
            nn.Linear(f_dim[1], f_dim[2], bias=False)
            )
        self.N2 = nn.LayerNorm(K)
        self.A2 = nn.Sequential(
            nn.ReLU(),
            nn.Linear(f_dim[2], f_dim[3], bias=False)
            )
        self.N3 =  nn.LayerNorm(K)

        self.A3 = nn.Sequential(
            nn.ReLU()
            )


        self.conc = nn.Linear(f_dim[n_l], 2,bias=False)


        self.A = A
        self.x = x
        self.degree = []
        self.variance = nn.Parameter(torch.rand(1))


    def gumbel(self,alpha,t):
        """ Generate Binary Concrete Vectors."""
        u = (-torch.log(-torch.log(gpu(torch.rand(alpha.size())))) + alpha)/t
        return F.softmax(u,dim=1)


    def _chain(self, X, call=None):
        """The region MLP, (variants, 1) -> (variants, 2) logits; call(m, x)
        replaces m(x) when given."""
        c = call or (lambda m, h: m(h))
        return c(self.conc, c(self.A3, c(self.N3, c(self.A2, c(self.N2, c(self.A1, c(self.N1, c(self.L1, X).T).T).T).T).T).T))

    def _chain_modules(self):
        return (self.L1, self.N1, self.A1, self.N2, self.A2, self.N3,
                self.A3, self.conc)

    def _chain_params(self):
        return [p for m in self._chain_modules() for p in m.parameters()]

    def _graphs(self, X, params):
        """This region's _RegionGraphs, (re)captured when X or a parameter
        moved; None where capture is unavailable or fails."""
        g = getattr(self, '_region_graphs', None)
        if g is False:
            return None
        if g is not None and g.key == _RegionGraphs._key(X, params):
            return g
        self._region_graphs = None
        try:
            if not REGION_GRAPHS:
                raise RuntimeError('region graphs disabled')
            g = _RegionGraphs(self, X, params)
        except Exception:
            self._region_graphs = False
            return None
        self._region_graphs = g
        return g

    def release_graphs(self):
        self._region_graphs = None

    def forward(self, T, samples, lean=False):
        """ The inference module which generates the parameters of the binary
        concrete distribution and generate samples of binary concrete vectors.

        lean=True (joint trainer): draw only the `samples` vectors and return
        None for the two single draws, skipping their host uniforms and the
        host copy/NaN check. Same distribution, but the host RNG stream
        advances less, so later draws differ from the default path's.
        """

        eps = gpu_const(10**-7)
        X   = self.x.unsqueeze(1)
        if lean and torch.is_grad_enabled() and X.is_cuda:
            # Recompute activations in the region's own backward (no RNG in
            # the chain, so this is exact).
            params = self._chain_params()
            g = self._graphs(X, params)
            if g is not None:
                out = _RegionGraphRecompute.apply(X, g, *params)
            else:
                out = _RegionRecompute.apply(X, self, *params)
        else:
            out = self._chain(X)
        imp     = gpu(torch.exp(out))
        imp_o   = imp[:,1]/torch.sum(imp,dim=1)
        if lean:
            eps = gpu_const(10**-6)
            z_N = self.gumbel(torch.log(imp.repeat(samples, 1)+eps), T)
            return z_N[:,1].reshape(samples,len(imp_o)), None, None, imp_o
        self.imp = cpu(imp_o.detach()).data.numpy()

        eps = gpu_const(10**-6)
        if self.training:
                 z_N     = self.gumbel(torch.log(imp.repeat(samples, 1)+eps), T)
                 z_N1    = self.gumbel(torch.log(imp.repeat(1, 1)+eps), T)
                 z_N2    = self.gumbel(torch.log(imp.repeat(1, 1)+eps), T)
                 if torch.isnan(torch.max(z_N)):
                     print(torch.max(z_N))

                 bin_concrete =  z_N[:,1].reshape(samples,len(imp_o))
                 bin_concrete1 = z_N1[:,1].reshape(1,len(imp_o))
                 bin_concrete2 = z_N2[:,1].reshape(1,len(imp_o))
        return bin_concrete,bin_concrete1,bin_concrete2, imp_o

class priornetwork(nn.Module):
    def __init__(self, bp, m, hidden_dims=[16, 8]):
        """
        bp: number of variants
        m: number of annotations per variant
        hidden_dims: list of hidden layer sizes for the shared MLP
        """
        super().__init__()
        # Shared MLP for each variant's annotation vector
        layers = []
        last_dim = m
        for h in hidden_dims:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        layers.append(nn.Linear(last_dim, 2, bias=False))  # Output 2 logits per variant
        self.mlp = nn.Sequential(*layers)
        self.softmax = nn.Softmax(dim=1)
        self.imp = []

    def gumbel(self, alpha, t):
        """ Generate Binary Concrete Vectors. """
        u = (-torch.log(-torch.log(rand_like_hostrng(alpha))) + alpha) / t
        return F.softmax(u, dim=1)

    def forward(self, X, T, samples):
        """
        X: (bp, m) annotation matrix
        T: temperature
        samples: number of MC samples
        """
        eps = 1e-7
        out = self.mlp(X)  # (bp, 2)
        imp = torch.exp(out)
        imp_o = imp[:, 1] / torch.sum(imp, dim=1)
        self.imp = imp_o.detach().cpu().numpy()

        if self.training:
            z_N = self.gumbel(torch.log(imp.repeat(samples, 1) + eps), T)
            z_N1 = self.gumbel(torch.log(imp.repeat(1, 1) + eps), T)
            z_N2 = self.gumbel(torch.log(imp.repeat(1, 1) + eps), T)
            bin_concrete = z_N[:, 1].reshape(samples, len(imp_o))
            bin_concrete1 = z_N1[:, 1].reshape(1, len(imp_o))
            bin_concrete2 = z_N2[:, 1].reshape(1, len(imp_o))
        else:
            bin_concrete = bin_concrete1 = bin_concrete2 = None

        return bin_concrete, bin_concrete1, bin_concrete2, imp_o


class _RowChunkedHead(torch.autograd.Function):
    """y = fn(X) for a row-wise fn, one chunk of rows at a time, each chunk
    first moved to `device` (a no-op when X is already there, an upload when
    X is in host memory). Nothing but X is kept: the backward recomputes fn
    chunk by chunk and sums the parameters' gradients over chunks (another
    summation order). No gradient flows to X."""

    @staticmethod
    def forward(ctx, X, chunk, fn, device, *params):
        ctx.X, ctx.chunk, ctx.fn, ctx.device, ctx.params = (X, chunk, fn,
                                                             device, params)
        return _chunked_apply(X, chunk, fn, device)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        X, fn, chunk, device, params = (ctx.X, ctx.fn, ctx.chunk, ctx.device,
                                        ctx.params)
        grads = [None] * len(params)
        live = [i for i, p in enumerate(params) if p.requires_grad]
        with torch.enable_grad():
            for lo in range(0, X.shape[0], chunk):
                y = fn(_upload(X, lo, lo + chunk, device))
                g = torch.autograd.grad(y, [params[i] for i in live],
                                        grad_out[lo:lo + chunk],
                                        allow_unused=True)
                for i, gi in zip(live, g):
                    if gi is None:
                        continue
                    grads[i] = gi if grads[i] is None else grads[i].add_(gi)
                del y, g
        return (None, None, None, None) + tuple(grads)


def _upload(X, lo, hi, device):
    """Rows lo:hi of X on `device` (asynchronous from pinned memory)."""
    return X[lo:hi].to(device, non_blocking=True)


def _chunked_apply(X, chunk, fn, device):
    """fn over row chunks of X, each moved to `device` in turn."""
    n = X.shape[0]
    out = None
    for lo in range(0, n, chunk):
        y = fn(_upload(X, lo, lo + chunk, device))
        if out is None:
            out = y.new_empty((n,) + tuple(y.shape[1:]))
        out[lo:lo + chunk] = y
    if out is None:
        out = fn(X[:0].to(device))
    return out


# Rows per uploaded chunk for a host X given no row_chunk.
HOST_CHUNK_ROWS = 65536



class LassoNetPrior(nn.Module):
    """
    LassoNet-based prior network for annotation feature selection.

    Implements the LassoNet architecture with:
    - Skip connections from input features directly to output (θ)
    - Hidden layers with hierarchy constraint
    - L1 penalty on skip connections induces feature sparsity

    The hierarchy constraint ensures: ||W^(1)_j||_2 ≤ M * |θ_j|
    If a feature's skip connection is zero, it cannot contribute through hidden layers.

    The head emits ONE logit per variant, and the first logit of the two-logit
    softmax used downstream is pinned at zero, so p_0 = sigmoid(logit). A
    two-logit softmax is invariant to adding the same function to both logits,
    so only their difference is identified; carrying that difference as the one
    column means the L1 threshold, the hierarchy gate and the reported
    importance all act on the same identified quantity. The earlier two-column
    head, which penalised both columns separately, has been removed.

    Reference: LeMeur et al., "LassoNet: A Neural Network with Feature Sparsity"
    """

    def __init__(self, m, hidden_dims=[32, 16], M=10.0):
        """
        Args:
            m: number of input annotations per variant
            hidden_dims: list of hidden layer sizes
            M: hierarchy constraint multiplier (larger M = looser constraint)
        """
        super().__init__()
        self.m = m  # number of input features
        self.hidden_dims = hidden_dims
        self.M = M
        n_out = 1  # one identified logit per variant; see the class docstring

        # Skip connection: direct path from input features to output
        # θ has shape (m, 1): one coefficient per annotation.
        self.skip = nn.Linear(m, n_out, bias=False)

        # First hidden layer - weights constrained by hierarchy
        # W^(1) has shape (m, hidden_dims[0])
        self.first_hidden = nn.Linear(m, hidden_dims[0], bias=True)

        # Remaining hidden layers (unconstrained)
        layers = []
        last_dim = hidden_dims[0]
        for h in hidden_dims[1:]:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h

        # Final layer from hidden to output
        layers.append(nn.Linear(last_dim, n_out, bias=False))
        self.hidden_layers = nn.Sequential(*layers)

        self.relu = nn.ReLU()
        self.imp = []

        # Track feature importance (based on |θ|)
        self.feature_importance = None

    def get_skip_weights(self):
        """Return the skip connection weights θ (m x 1)."""
        return self.skip.weight.T  # Transpose to get (m, 1)

    def get_first_layer_weights(self):
        """Return the first hidden layer weights W^(1) (hidden_dim x m)."""
        return self.first_hidden.weight  # Shape: (hidden_dims[0], m)

    def compute_feature_importance(self):
        """
        Compute feature importance as |theta_j|.

        theta_j is annotation j's coefficient on the single identified logit, so
        its magnitude is how much annotation j moves the log-odds of the causal
        class through the linear path. It is the same quantity the L1 threshold
        and the hierarchy gate act on.

        Returns tensor of shape (m,).
        """
        theta = self.get_skip_weights()          # (m, 1)
        importance = torch.abs(theta[:, 0])      # magnitude of contribution
        self.feature_importance = importance.detach().cpu().numpy()
        return importance

    def l1_penalty(self):
        """
        Compute L1 penalty on skip connection weights.
        Returns scalar L1 norm of θ (for logging only, not backpropagated).
        """
        theta = self.get_skip_weights()
        return torch.sum(torch.abs(theta))

    def proximal_l1(self, lambda_l1, lr):
        """
        Apply proximal operator for L1 on skip weights (soft-thresholding).

        Instead of backpropagating through |θ| (which has a discontinuous
        gradient at zero and can produce NaN via Adam momentum), this applies
        the closed-form proximal step:
            θ ← sign(θ) * max(|θ| - λ·lr, 0)

        Must be called after optimizer.step() and before apply_hierarchy_constraint().
        """
        with torch.no_grad():
            w = self.skip.weight.data          # (1, m)
            threshold = lambda_l1 * lr
            self.skip.weight.data = torch.sign(w) * torch.clamp(torch.abs(w) - threshold, min=0.0)

    def apply_hierarchy_constraint(self):
        """
        Apply the LassoNet hierarchy constraint via proximal operator.

        For each feature j: ||W^(1)_j||_2 ≤ M * |θ_j|

        This should be called after each optimizer step.
        """
        with torch.no_grad():
            theta = self.get_skip_weights()  # (m, 1)
            W1 = self.get_first_layer_weights()  # (hidden_dims[0], m)

            # All features at once, no host sync. Each layout sums a column in
            # the order torch.norm(W1[:, j]) does on that device (CUDA: widths
            # up to 64), so this matches the per-feature loop bit for bit.
            theta_norm = torch.linalg.vector_norm(theta, dim=1)  # ||θ_j||_2
            if W1.is_cuda:
                W1_norm = torch.linalg.vector_norm(W1.t().contiguous(), dim=1)
            else:
                W1_norm = torch.linalg.vector_norm(W1, dim=0)    # ||W^(1)_j||_2

            # Hierarchy constraint: ||W^(1)_j||_2 ≤ M * ||θ_j||_2
            max_allowed = self.M * theta_norm

            # Scale down the violating columns; the others are multiplied by 1
            shrink = (W1_norm > max_allowed) & (W1_norm > 0)
            scale = torch.where(shrink, max_allowed / W1_norm,
                                torch.ones_like(W1_norm))
            W1.mul_(scale)

    def gumbel(self, alpha, t):
        """Generate Binary Concrete Vectors."""
        u = (-torch.log(-torch.log(rand_like_hostrng(alpha) + 1e-10) + 1e-10) + alpha) / t
        return F.softmax(u, dim=1)

    def _hidden(self, X):
        """The hidden path, X -> (bp, 1)."""
        return self.hidden_layers(self.relu(self.first_hidden(X)))

    def _hidden_params(self):
        return (list(self.first_hidden.parameters())
                + list(self.hidden_layers.parameters()))

    def _logit(self, X):
        """The identified logit, skip path plus hidden path, X -> (bp, 1)."""
        return self.skip(X) + self._hidden(X)

    def forward(self, X, T, samples, p0_only=False, row_chunk=0):
        """
        Forward pass through LassoNet.

        Args:
            X: (bp, m) annotation matrix. If it is on another device than the
                head (pinned host memory under a CUDA head), it is uploaded
                row_chunk (or HOST_CHUNK_ROWS) rows at a time, in the forward
                and again in the backward.
            T: temperature for Gumbel-Softmax
            samples: number of MC samples
            row_chunk: if 0 < row_chunk < bp under autograd, run the hidden
                path in chunks of this many rows, recomputed in the backward,
                so its (bp, width) activations are never all alive. p_0 is
                unchanged; weight gradients are summed in another order.

        Returns:
            bin_concrete, bin_concrete1, bin_concrete2, imp_o
        """
        eps = 1e-7

        dev = self.skip.weight.device
        if X.device != dev:
            # Host X: skip and hidden paths both run per uploaded chunk.
            chunk = int(row_chunk) if row_chunk and row_chunk > 0 else HOST_CHUNK_ROWS
            if torch.is_grad_enabled():
                params = [self.skip.weight] + self._hidden_params()
                out = _RowChunkedHead.apply(X, chunk, self._logit, dev,
                                            *params)  # (bp, 1)
            else:
                out = _chunked_apply(X, chunk, self._logit, dev)
            return self._finish(out, T, samples, p0_only, eps)

        # Skip connection path
        skip_out = self.skip(X)  # (bp, 1)

        # Hidden layer path
        if (row_chunk and 0 < row_chunk < X.shape[0]
                and torch.is_grad_enabled() and not X.requires_grad):
            hidden_out = _RowChunkedHead.apply(
                X, int(row_chunk), self._hidden, dev,
                *self._hidden_params())  # (bp, 1)
        else:
            h = self.relu(self.first_hidden(X))  # (bp, hidden_dims[0])
            hidden_out = self.hidden_layers(h)  # (bp, 1)

        # Combine skip and hidden paths into the one identified logit, then pin
        # a zero first logit beside it. The (bp, 2) shape leaves every downstream
        # consumer - imp_o, the Gumbel draws - unchanged, and the softmax below
        # is sigmoid(logit) up to its 1e-7 stabiliser.
        out = skip_out + hidden_out  # (bp, 1)
        return self._finish(out, T, samples, p0_only, eps)

    def _finish(self, out, T, samples, p0_only, eps):
        """p_0 and the draws from the (bp, 1) identified logit `out`."""
        # Stash the identified logit for anchor_prior_mass. p_0 = sigmoid(logit)
        # pins only the prior's SHAPE; its total is unidentified, and when the
        # joint trainer anchors sum(p_0) it must renormalise in LOG space.
        # Renormalising the sigmoids themselves (p_0 * mass / sum(p_0)) is
        # algebraically the same but numerically fatal: normalising makes the
        # overall logit scale a FLAT direction in the loss, so it drifts freely,
        # and once it drifts negative sum(p_0) underflows, mass/sum overflows and
        # 0 * inf = nan. Measured on real 1000G LD, that killed training at
        # iteration ~1110 of 2000. A softmax over this logit is invariant to the
        # same shift but subtracts the max internally, so the drift is harmless.
        self.last_logit = out[:, 0]
        out = torch.cat([torch.zeros_like(out), out], dim=1)  # (bp, 2)

        # Convert to probabilities
        imp = torch.exp(out)
        imp_o = imp[:, 1] / (torch.sum(imp, dim=1) + eps)
        # Both lines below are device->host transfers, i.e. hard sync points.
        # Under p0_only they run 1500 times a scenario instead of 15000, and
        # neither result is used during training: run_joint's final pass calls
        # this head again in eval mode (p0_only=False) to populate
        # feature_importance for the CSV.
        if not p0_only:
            self.imp = imp_o.detach().cpu().numpy()
            self.compute_feature_importance()

        # p0_only: the joint trainer uses ONLY imp_o (= p_0) and discards the
        # three Binary Concrete draws below, so drawing them is 45,000 wasted
        # dispatches per ten-region scenario. Default False keeps the
        # single-locus path (functional_beatrice) bit-identical.
        if self.training and not p0_only:
            z_N = self.gumbel(torch.log(imp.repeat(samples, 1) + eps), T)
            z_N1 = self.gumbel(torch.log(imp.repeat(1, 1) + eps), T)
            z_N2 = self.gumbel(torch.log(imp.repeat(1, 1) + eps), T)
            bin_concrete = z_N[:, 1].reshape(samples, len(imp_o))
            bin_concrete1 = z_N1[:, 1].reshape(1, len(imp_o))
            bin_concrete2 = z_N2[:, 1].reshape(1, len(imp_o))
        else:
            bin_concrete = bin_concrete1 = bin_concrete2 = None

        return bin_concrete, bin_concrete1, bin_concrete2, imp_o

class finemapper():
    def __init__(self, model, opt, sch):
        self.model = model
        self.opt = opt
        self.scheduler = sch


    def abf(self, z, ld, memo, n_sub, sigma_sq, cc, p0, K_C, eps):

        id_sort = np.argsort(cpu(cc).data.numpy())[::-1]
        id_sort = id_sort[:K_C]

        cc_t = cc[list(id_sort)]

        ind = sorted(id_sort[cpu(torch.where(cc_t>eps)[0]).data.numpy()])
        ind_m  = tuple(ind)
        cc = gpu(torch.ones(len(z)))

        if len(ind)>0:
            if ind_m in memo:
                return memo[ind_m]

            U =  n_sub*torch.diag(sigma_sq*cc)[:,ind]
            V = ld[ind,:]

            inv            = torch.inverse(gpu(torch.eye(len(ind))) + torch.mm(V,U))

            sigma_inv      = torch.mm(torch.mm(U,inv),V)

            sigma          = gpu(torch.eye(len(ind))) + torch.mm(V,U)

            sigma2         = torch.matmul(torch.matmul(z.T, sigma_inv),self.S)/2

            prior = 1 - p0
            prior[ind] = p0[ind]

            res =  -torch.logdet(sigma)/2 + sigma2 + torch.sum(torch.log(prior))


            memo[ind_m] = float(res.detach().cpu().numpy().squeeze())

            return res
        else:
            return


    def train(self, z_score, ld, temp, n_samples, sigma_sq, n_sub, p_0, num_iter, memo, epp, K_C, gamma):
        self.model.train()  # make training mode explicit

        sigma_sq = gpu_ts(sigma_sq)
        eps = gpu_ts(1e-7)
        ll_lik, ll_kl, ll_total = [], [], []
        M = len(z_score)

        for n_b in range(num_iter):
            Z  = Variable(z_score)
            LD = Variable(ld)

            self.opt.zero_grad()
            for p in self.model.parameters():
                p.requires_grad = True

            c, c1, c2, imp = self.model(temp, n_samples)
            loss = gpu_ts(0.0)
            lik_loss = gpu_ts(0.0)

            Z = Z.unsqueeze(1)

            valid_samples = 0
            best_u, best_ind = None, None  # for stable KL index choice

            for i in range(n_samples):
                # always keep at least one index; remove hard 0.01 gate
                u, ind = torch.topk(c[i], max(1, K_C))
                if ind.numel() == 0:
                    continue

                valid_samples += 1
                K_C_eff = ind.numel()
                cc = c[i]

                # optional memo usage
                if epp > 0:
                    self.abf(Z, ld, memo, n_sub, sigma_sq, cc, p_0, K_C_eff, gamma)

                U = n_sub * torch.diag(sigma_sq * cc)[:, ind]
                V = LD[ind, :]

                eyeKC = gpu(torch.eye(K_C_eff))
                eyeM  = gpu(torch.eye(M))

                inv = torch.inverse(eyeKC + torch.mm(V, U))
                sigma_inv = eyeM - torch.mm(torch.mm(U, inv), V)

                sigma = eyeKC + torch.mm(V, U)
                # tiny jitter for stability
                sigma = sigma + 1e-6 * eyeKC

                sigma2 = -torch.matmul(torch.matmul(Z.T, sigma_inv), self.S) / 2
                log_likelihood = -torch.logdet(sigma) / 2 + sigma2

                if not torch.isfinite(log_likelihood):
                    continue  # skip this sample if it’s numerically bad

                lik_loss += -log_likelihood.squeeze()
                loss     += -log_likelihood.squeeze()

                if (best_u is None) or (u.max() > best_u.max()):
                    best_u, best_ind = u, ind

            # if no valid samples, fall back to top-1 from the first sample
            if valid_samples == 0:
                best_ind = torch.topk(c[0], 1).indices
                valid_samples = 1  # to avoid div by zero

            # KL on a stable index set
            x2 = imp[best_ind]
            x1 = p_0[best_ind]
            kl_loss = torch.sum(x2 * (torch.log(x2 + eps) - torch.log(x1 + eps))) + \
                  torch.sum((1 - x2) * (torch.log(1 - x2 + eps) - torch.log(1 - x1 + eps)))

            loss_f = (loss / valid_samples) + kl_loss
            loss_f.backward()
            self.opt.step()

            ll_lik.append(cpu(lik_loss.detach()).data.numpy() / valid_samples)
            ll_kl.append(cpu(kl_loss.detach()).data.numpy())
            ll_total.append(cpu(loss_f.detach()).data.numpy())

        # always return scalars so your histories grow by exactly one per epoch
        return [np.mean(ll_total)], [np.mean(ll_lik)], [np.mean(ll_kl)]






class finemapper_lassonet():
    """
    Fine-mapper using LassoNet prior network for annotation feature selection.
    """
    def __init__(self, model, prior_network, opt, sch, lambda_l1, lambda_reg):
        self.model = model
        self.prior_network = prior_network  # LassoNetPrior instance
        self.opt = opt
        self.scheduler = sch
        self.lambda_l1 = lambda_l1  # L1 penalty weight for skip connections
        self.lambda_reg = lambda_reg  # Additional regularization

    def abf(self, z, ld, memo, n_sub, sigma_sq, cc, p0, K_C, eps):
        id_sort = np.argsort(cpu(cc).data.numpy())[::-1]
        id_sort = id_sort[:K_C]

        cc_t = cc[list(id_sort)]

        ind = sorted(id_sort[cpu(torch.where(cc_t > eps)[0]).data.numpy()])
        ind_m = tuple(ind)
        cc = gpu(torch.ones(len(z)))

        if len(ind) > 0:
            if ind_m in memo:
                return memo[ind_m]

            U = n_sub * torch.diag(sigma_sq * cc)[:, ind]
            V = ld[ind, :]

            inv = torch.inverse(gpu(torch.eye(len(ind))) + torch.mm(V, U))
            sigma_inv = torch.mm(torch.mm(U, inv), V)
            sigma = gpu(torch.eye(len(ind))) + torch.mm(V, U)
            sigma2 = torch.matmul(torch.matmul(z.T, sigma_inv), self.S) / 2

            prior = 1 - p0
            prior[ind] = p0[ind]

            res = -torch.logdet(sigma) / 2 + sigma2 + torch.sum(torch.log(prior))
            memo[ind_m] = float(res.detach().cpu().numpy().squeeze())

            return res
        else:
            return

    def train(self, z_score, ld, v, temp, n_samples, sigma_sq, n_sub, num_iter, memo, epp, K_C, gamma):
        """Training loop with LassoNet prior (with hierarchy constraint and L1 penalty)."""
        self.model.train()
        self.prior_network.train()

        sigma_sq = gpu_ts(sigma_sq)
        eps = gpu_ts(1e-7)
        ll_lik, ll_kl, ll_l1, ll_reg, ll_total = [], [], [], [], []
        M = len(z_score)

        for n_b in range(num_iter):
            Z = Variable(z_score)
            LD = Variable(ld)
            v = Variable(v)

            self.opt.zero_grad()
            for p in self.model.parameters():
                p.requires_grad = True
            for p in self.prior_network.parameters():
                p.requires_grad = True

            c, c1, c2, imp = self.model(temp, n_samples)
            _, _, _, p_0 = self.prior_network(v, temp, 1)

            loss = gpu_ts(0.0)
            lik_loss = gpu_ts(0.0)
            Z = Z.unsqueeze(1)

            valid_samples = 0
            best_u, best_ind = None, None

            for i in range(n_samples):
                u, ind = torch.topk(c[i], max(1, K_C))
                if ind.numel() == 0:
                    continue

                valid_samples += 1
                K_C_eff = ind.numel()
                cc = c[i]

                if epp > 0:
                    self.abf(Z, LD, memo, n_sub, sigma_sq, cc, p_0, K_C_eff, gamma)

                U = n_sub * torch.diag(sigma_sq * cc)[:, ind]
                V = LD[ind, :]

                eyeKC = gpu(torch.eye(K_C_eff))
                eyeM = gpu(torch.eye(M))

                inv = torch.inverse(eyeKC + torch.mm(V, U))
                sigma_inv = eyeM - torch.mm(torch.mm(U, inv), V)

                sigma = eyeKC + torch.mm(V, U)
                sigma = sigma + 1e-6 * eyeKC

                sigma2 = -torch.matmul(torch.matmul(Z.T, sigma_inv), self.S) / 2
                log_likelihood = -torch.logdet(sigma) / 2 + sigma2

                if not torch.isfinite(log_likelihood):
                    continue

                lik_loss += -log_likelihood.squeeze()
                loss += -log_likelihood.squeeze()

                if (best_u is None) or (u.max() > best_u.max()):
                    best_u, best_ind = u, ind

            if valid_samples == 0:
                best_ind = torch.topk(c[0], 1).indices
                valid_samples = 1

            # KL divergence on stable indices
            x2 = imp[best_ind]
            x1 = p_0[best_ind]
            kl_loss = torch.sum(x2 * (torch.log(x2 + eps) - torch.log(x1 + eps))) + \
                      torch.sum((1 - x2) * (torch.log(1 - x2 + eps) - torch.log(1 - x1 + eps)))

            # Additional regularization on p_0
            reg_p0 = torch.sum((p_0) ** 2)
            reg_loss = self.lambda_reg * reg_p0

            # L1 is NOT in the differentiable loss — applied as proximal step below
            loss_f = (loss / valid_samples) + kl_loss + reg_loss
            loss_f.backward()
            self.opt.step()

            # Proximal L1 on skip connections (soft-thresholding, no NaN risk)
            current_lr = self.opt.param_groups[0]['lr']
            self.prior_network.proximal_l1(self.lambda_l1, current_lr)

            # Apply hierarchy constraint after proximal step
            self.prior_network.apply_hierarchy_constraint()

            # Log L1 for monitoring (detached, not backpropagated)
            with torch.no_grad():
                l1_loss = self.lambda_l1 * self.prior_network.l1_penalty()

            ll_lik.append(cpu(lik_loss.detach()).data.numpy() / valid_samples)
            ll_kl.append(cpu(kl_loss.detach()).data.numpy())
            ll_l1.append(cpu(l1_loss.detach()).data.numpy())
            ll_reg.append(cpu(reg_loss.detach()).data.numpy())
            ll_total.append(cpu(loss_f.detach()).data.numpy() + cpu(l1_loss.detach()).data.numpy())

        return [np.mean(ll_total)], [np.mean(ll_lik)], [np.mean(ll_kl)], [np.mean(ll_l1)], [np.mean(ll_reg)]


class finemapper_annot():
    def __init__(self, model, prior_network, opt, sch, lambda_reg):
        self.model = model
        self.prior_network = prior_network
        self.opt = opt
        self.scheduler = sch
        self.lambda_reg = lambda_reg

    def abf(self, z, ld, memo, n_sub, sigma_sq, cc, p0, K_C, eps):

        id_sort = np.argsort(cpu(cc).data.numpy())[::-1]
        id_sort = id_sort[:K_C]

        cc_t = cc[list(id_sort)]

        ind = sorted(id_sort[cpu(torch.where(cc_t>eps)[0]).data.numpy()])
        ind_m  = tuple(ind)
        cc = gpu(torch.ones(len(z)))

        if len(ind)>0:
            if ind_m in memo:
                return memo[ind_m]

            U =  n_sub*torch.diag(sigma_sq*cc)[:,ind]
            V = ld[ind,:]

            inv            = torch.inverse(gpu(torch.eye(len(ind))) + torch.mm(V,U))

            sigma_inv      = torch.mm(torch.mm(U,inv),V)

            sigma          = gpu(torch.eye(len(ind))) + torch.mm(V,U)

            sigma2         = torch.matmul(torch.matmul(z.T, sigma_inv),self.S)/2

            prior = 1 - p0
            prior[ind] = p0[ind]

            res =  -torch.logdet(sigma)/2 + sigma2 + torch.sum(torch.log(prior))


            memo[ind_m] = float(res.detach().cpu().numpy().squeeze())

            return res
        else:
            return

    def train(self, z_score, ld, v, temp, n_samples, sigma_sq, n_sub, num_iter, memo, epp, K_C, gamma):
        """Training loop with annotations (robust: no silent early-returns)."""
        self.model.train()
        self.prior_network.train()

        sigma_sq = gpu_ts(sigma_sq)
        eps = gpu_ts(1e-7)
        ll_lik, ll_kl, ll_reg, ll_total = [], [], [], []
        M = len(z_score)

        for n_b in range(num_iter):
            Z  = Variable(z_score)
            LD = Variable(ld)
            v  = Variable(v)

            self.opt.zero_grad()
            for p in self.model.parameters():
                p.requires_grad = True
            for p in self.prior_network.parameters():
                p.requires_grad = True

            c, c1, c2, imp  = self.model(temp, n_samples)
            _, _, _, p_0    = self.prior_network(v, temp, 1)

            loss = gpu_ts(0.0)
            lik_loss = gpu_ts(0.0)
            Z = Z.unsqueeze(1)

            valid_samples = 0
            best_u, best_ind = None, None

            for i in range(n_samples):
                u, ind = torch.topk(c[i], max(1, K_C))
                if ind.numel() == 0:
                    continue

                valid_samples += 1
                K_C_eff = ind.numel()
                cc = c[i]

                if epp > 0:
                    self.abf(Z, LD, memo, n_sub, sigma_sq, cc, p_0, K_C_eff, gamma)

                U = n_sub * torch.diag(sigma_sq * cc)[:, ind]
                V = LD[ind, :]

                eyeKC = gpu(torch.eye(K_C_eff))
                eyeM  = gpu(torch.eye(M))

                inv = torch.inverse(eyeKC + torch.mm(V, U))
                sigma_inv = eyeM - torch.mm(torch.mm(U, inv), V)

                sigma = eyeKC + torch.mm(V, U)
                sigma = sigma + 1e-6 * eyeKC

                sigma2 = -torch.matmul(torch.matmul(Z.T, sigma_inv), self.S) / 2
                log_likelihood = -torch.logdet(sigma) / 2 + sigma2

                if not torch.isfinite(log_likelihood):
                    continue

                lik_loss += -log_likelihood.squeeze()
                loss     += -log_likelihood.squeeze()

                if (best_u is None) or (u.max() > best_u.max()):
                    best_u, best_ind = u, ind

            if valid_samples == 0:
                best_ind = torch.topk(c[0], 1).indices
                valid_samples = 1

            # KL on stable indices
            x2 = imp[best_ind]
            x1 = p_0[best_ind]
            kl_loss = torch.sum(x2 * (torch.log(x2 + eps) - torch.log(x1 + eps))) + \
                    torch.sum((1 - x2) * (torch.log(1 - x2 + eps) - torch.log(1 - x1 + eps)))

            # regularization on p_0
            reg_p0 = torch.sum((p_0) ** 2)
            reg_loss = self.lambda_reg * reg_p0

            loss_f = (loss / valid_samples) + kl_loss + reg_loss
            loss_f.backward()
            self.opt.step()

            ll_lik.append(cpu(lik_loss.detach()).data.numpy() / valid_samples)
            ll_kl.append(cpu(kl_loss.detach()).data.numpy())
            ll_reg.append(cpu(reg_loss.detach()).data.numpy())
            ll_total.append(cpu(loss_f.detach()).data.numpy())

        return [np.mean(ll_total)], [np.mean(ll_lik)], [np.mean(ll_kl)], [np.mean(ll_reg)]

##################################################################

def main(options):
    """
    options: A dictionary of hyper-parameters.
    """
    start_time = time.time()
    ###################
    # Creat a folder to store figures.
    fig_location = os.path.join(options['target'],'figures')
    if os.path.exists(fig_location):
            shutil.rmtree(fig_location)
    os.mkdir(fig_location)
    ###################
    try:
        names = list(pd.read_table(options['z'],  sep=' ', header=None).to_numpy()[:,0])
        options['names'] = names
        Z  = gpu_t(pd.read_table(options['z'],  sep=' ', header=None).to_numpy()[:,1].astype(float))
        if torch.max(Z)==torch.inf:
            print('Z vector has inf as an element, converting it to 200')
            Z[torch.where(Z==torch.inf)[0]] = 200

        LD = gpu_t(pd.read_table(options['LD'], sep=' ', header=None).to_numpy())

        if options['annot_given']:
            v  = gpu_t(pd.read_table(options['annot'],  sep=None, engine = 'python', header=None).to_numpy()[:,1:].astype(float))

            if torch.max(v)==torch.inf:
                print('v vector has inf as an element, converting it to 200')
                v[torch.where(v==torch.inf)[0]] = 200
            print(f"v shape {v.shape}")

    except BaseException as be:
        print(be)
        return

    print(f"Annot given? {options['annot_given']}")

    if LD.size()[0]!=LD.size()[1]:
        return print('\n LD is not a square matrix')
    if LD.size()[0]!=Z.size()[0]:
        return print("\n Dimension of Z and dimension of LD are not same. Dim of Z = {}, dim of LD = {}".format(list(Z.size()), list(LD.size()) ))
    if options['annot_given']:
        if Z.size()[0]!=v.size()[0]:
            return print("\n Dimension of Z and dimension of v are not same. Dim of Z = {}, dim of v = {}".format(list(Z.size()), list(v.size()) ))


    bp  = len(Z) # Number of variants..
    LD = regularize_ld(LD)

    n_sub    = gpu_ts(options['n_sub'])

    if len(options['loc_true'])!=0:
        loc      = options['loc_true']
    else:
        loc = []


    ## Hyperparamters
    n_samples = options['MCMC_samples']
    sigma_sq =  options['sigma_sq']
    n_epochs = options['max_iter']
    temp_lower_bound = gpu_ts(options['temp_lower_bound'])
    K_C = min(bp,options['sparsity_cl'])
    gamma_sp = options['gamma']
    num_iter = 1
    prior_neural_network_layers = options['prior_neural_network']
    lambda_reg = options['prior_regularisation']
    lambda_l1 = options.get('lambda_l1', 0.01)  # L1 penalty for LassoNet
    hierarchy_M = options.get('hierarchy_M', 10.0)  # Hierarchy constraint multiplier

    model = gpu(network(len(Z), [1]+options['NN'], 3, LD, Z))

    if options['annot_given']:
        # Use LassoNet prior for feature selection
        prior_network = gpu(LassoNetPrior(
            m=v.shape[1],
            hidden_dims=prior_neural_network_layers,
            M=hierarchy_M
        ))
        print(f"Using LassoNet prior with {v.shape[1]} annotations, hidden_dims={prior_neural_network_layers}, M={hierarchy_M}, lambda_l1={lambda_l1}")

        # Load pre-trained prior weights if provided
        if options['prior_weights'] and os.path.exists(options['prior_weights']):
            print(f"Loading prior network weights from: {options['prior_weights']}")
            checkpoint = torch.load(options['prior_weights'], map_location='cpu')

            # Check architecture compatibility. A checkpoint from the removed
            # two-logit head carries a two-row skip layer and cannot be loaded.
            skip_shape = tuple(checkpoint['state_dict']['skip.weight'].shape)
            if skip_shape[0] != 1:
                raise ValueError(f"Prior weights were saved by the removed two-logit LassoNet head "
                                 f"(skip layer {skip_shape}); the head now emits one logit per "
                                 f"variant, so retrain the prior.")
            if checkpoint.get('n_annotations') != v.shape[1]:
                raise ValueError(f"Annotation dimension mismatch: weights expect {checkpoint.get('n_annotations')} annotations, but data has {v.shape[1]}")
            if checkpoint.get('hidden_dims') != prior_neural_network_layers:
                raise ValueError(f"Hidden dims mismatch: weights expect {checkpoint.get('hidden_dims')}, but config has {prior_neural_network_layers}")

            prior_network.load_state_dict(checkpoint['state_dict'])
            print("Prior network weights loaded successfully.")

        params = list(model.parameters()) + list(prior_network.parameters())
    else:
        try:
            prior_loc = options['prior_location']
            p_0 = gpu_t(pd.read_table(prior_loc,  sep=' ', header=None).to_numpy()[:,1].astype(float))
        except:
            p_0 = gpu_t(np.array([1/len(Z)]*len(Z)))
        params = list(model.parameters())

    opt_j = optim.Adam(params, lr=0.002, betas=(0.9, 0.999), weight_decay=0)
    scheduler_j = torch.optim.lr_scheduler.StepLR(opt_j, step_size=1000, gamma=0.5)

    if options['annot_given']:
        # Use LassoNet finemapper with L1 penalty and hierarchy constraint
        F_map = finemapper_lassonet(model, prior_network, opt_j, scheduler_j, lambda_l1, lambda_reg)
    else:
        F_map = finemapper(model, opt_j, scheduler_j)
    F_map.S = torch.matmul(torch.inverse(LD),Z.unsqueeze(1))
    F_map.logdetLD = torch.logdet(LD)

    Loss = []
    Loss_lik=[]
    Loss_kl=[]
    Loss_l1 = []  # L1 penalty loss for LassoNet
    Loss_reg = []
    memo ={}

    pip = np.zeros(len(Z))
    for n in tqdm(range(n_epochs+1)):
        temp  = torch.max(temp_lower_bound,gpu_ts(np.exp(-0.0001*n)))
        if options['annot_given']:
            # LassoNet returns 5 values: total, lik, kl, l1, reg
            ll, ll_lik, ll_kl, ll_l1, ll_reg = F_map.train(Z, LD, v, temp, n_samples, sigma_sq,\
                                       n_sub, num_iter, memo, n, K_C, gamma_sp)
        else:
            ll, ll_lik,ll_kl = F_map.train(Z, LD, temp, n_samples, sigma_sq,\
                                       n_sub, p_0, num_iter, memo, n, K_C, gamma_sp)
        F_map.scheduler.step()
        Loss.extend(ll)
        Loss_lik.extend(ll_lik)
        Loss_kl.extend(ll_kl)
        if options['annot_given']:
            Loss_l1.extend(ll_l1)
            Loss_reg.extend(ll_reg)


        if n==n_epochs:
            if options['annot_given']:
                _, _, _, p_0 = prior_network(v, temp, 1)
            mean_memo = reformat_memo(memo, p_0)
            pip = calculate_pip(memo, bp)
            if options['annot_given']:
                # Include feature importance from LassoNet
                feature_importance = prior_network.feature_importance
                res_to_save={
                    'loss': Loss,
                    'lik_loss': Loss_lik,
                    'kl_loss': Loss_kl,
                    'l1_loss': Loss_l1,
                    'reg_loss': Loss_reg,
                    'imp': F_map.model.imp,
                    'loc': loc,
                    # computed just above: it used to be inserted here while
                    # still np.zeros, because calculate_pip rebinds the name
                    # instead of mutating the array, so res['pip'] was always 0.
                    'pip': pip,
                    'memo': memo,
                    'mean_memo': mean_memo,
                    'feature_importance': feature_importance
                }
            else:
                res_to_save={'loss':Loss,'lik_loss':Loss_lik,'kl_loss':Loss_kl, 'imp':F_map.model.imp,'loc':loc, 'pip':pip,'memo':memo, 'mean_memo':mean_memo}
            save_object(res_to_save, os.path.join(options['target'],'res'))


        if (n==(n_epochs//2) and n>0 and options['plot_loss'])or (n==n_epochs):
            real = np.zeros(len(Z))
            if len(options['loc_true'])!=0:
                real[loc] = 1
                plt.stem(real, linefmt='r-', markerfmt='ro')
            plt.stem(real, linefmt='r-', markerfmt='ro')
            plt.stem(pip)
            plt.xlabel('variants')
            plt.ylabel('PIP')
            plt.savefig(os.path.join(fig_location, 'pip.pdf'))
            plt.close()

            plt.plot(Loss)
            plt.xlabel('epochs')
            plt.ylabel('Total Loss')
            plt.title('total loss')
            plt.savefig(os.path.join(fig_location,'total_loss.pdf'))
            plt.close()

            plt.plot(Loss_lik)
            plt.xlabel('epochs')
            plt.ylabel('Likelihood Loss')
            plt.title('lik loss')
            plt.savefig(os.path.join(fig_location,'lik_loss.pdf'))
            plt.close()

            plt.plot(Loss_kl)
            plt.title('kl loss')
            plt.xlabel('epochs')
            plt.ylabel('KL Regularization Loss')
            plt.savefig(os.path.join(fig_location,'kl_loss.pdf'))
            plt.close()

            if options['annot_given']:
                # Plot L1 loss
                plt.plot(Loss_l1)
                plt.title('L1 Sparsity Loss (LassoNet)')
                plt.xlabel('epochs')
                plt.ylabel('L1 Loss')
                plt.savefig(os.path.join(fig_location,'l1_loss.pdf'))
                plt.close()

                plt.plot(Loss_reg)
                plt.title('reg loss')
                plt.xlabel('epochs')
                plt.ylabel('Regularization Loss')
                plt.savefig(os.path.join(fig_location,'reg_loss.pdf'))
                plt.close()

                # Plot feature importance from LassoNet
                if prior_network.feature_importance is not None:
                    feat_imp = prior_network.feature_importance
                    plt.figure(figsize=(12, 4))
                    plt.bar(range(len(feat_imp)), feat_imp)
                    plt.xlabel('Annotation Index')
                    plt.ylabel('Feature Importance (|θ|)')
                    plt.title('LassoNet Feature Importance')
                    plt.savefig(os.path.join(fig_location,'feature_importance.pdf'))
                    plt.close()

            real = np.zeros(len(Z))
            if len(options['loc_true'])!=0:
                real[loc] = 1
                plt.stem(real, linefmt='r-', markerfmt='ro')
            plt.stem(F_map.model.imp)
            plt.savefig(os.path.join(fig_location,'binary_concrete_prob.pdf'))
            plt.close()

    # Save prior network weights if requested
    if options['annot_given'] and options['return_weights']:
        weights_path = os.path.join(options['target'], 'prior_network_weights.pt')
        checkpoint = {
            'state_dict': prior_network.state_dict(),
            'n_annotations': v.shape[1],
            'hidden_dims': prior_neural_network_layers,
            'hierarchy_M': hierarchy_M,
            'feature_importance': prior_network.feature_importance
        }
        torch.save(checkpoint, weights_path)
        print(f"Prior network weights saved to: {weights_path}")

    # Save feature importance to CSV
    if options['annot_given'] and prior_network.feature_importance is not None:
        feat_imp_df = pd.DataFrame({
            'annotation_index': range(len(prior_network.feature_importance)),
            'importance': prior_network.feature_importance
        })
        feat_imp_df = feat_imp_df.sort_values('importance', ascending=False)
        feat_imp_df.to_csv(os.path.join(options['target'], 'feature_importance.csv'), index=False)
        print(f"Feature importance saved to: {os.path.join(options['target'], 'feature_importance.csv')}")

        # Print top 10 important features
        print("\nTop 10 most important annotations:")
        print(feat_imp_df.head(10).to_string(index=False))

    if options['get_cred']:
        gen_cred.main(options)
    else:
        df = {'variant_index':list(range(bp)),'pip':pip, 'variant_names':names}
        df = pd.DataFrame(df)
        df.to_csv(os.path.join(options['target'],'pip.csv'), index=False)

    finish_time = time.time()

    f = open(os.path.join(options['target'],'time'),'w')
    f.write(str(finish_time-start_time))
    f.close()
