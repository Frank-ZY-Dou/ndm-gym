"""The fused read-out of RigidFormerNet (ndm_gym/kernels/rf_head.py, ``--rf_fused_readout``) against
``RigidFormerNet._readout`` on the GPU (skipped without CUDA): the output and the gradients of the tokens' features on the
two read-out layers, for one token per body and merged tokens (``--rf_merge``: from the tokens' rows, the default, and
per body), over batch sizes (one, odd, not a multiple of a tile's environments) and the kernels' tile knobs;
determinism; RigidFormerNet with the fused read-out
beside the fused blocks, eager and compiled, with frozen parameters (the policy's BPTT) and trained ones (the read-out
then runs in PyTorch: the same bits as without the option); the read-out in PyTorch through the heads' products with the
output projection (``--rf_readout_fold_heads``); the refusals. The reference runs as the world models run
it, under bf16 autocast; the fused kernels round to bf16 only at the matrix products' inputs and multiply by the product
of the output projection and the heads, so their distance to the fp32 reference must not exceed the autocast
reference's own (both measured on the same inputs). The flags' mapping and refusals are also checked on CPU.
"""

import pytest
import torch

DEV = "cuda"
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused read-out needs a CUDA GPU")
NETS = [("none", 2, 3), ("joints", 2, 2), ("distal", 8, 2)]  # merge, registers, layers: 32 or 16 tokens


def _errors(a, b):
    """Maximum absolute error and relative error of the norm of a against the reference b."""
    d = (a.float() - b.float()).abs()
    return float(d.max()), float(d.norm() / b.float().norm().clamp(min=1e-30))


def _assert_at_bf16_rounding(fused, ref16, ref32, what, rel_factor=1.5):
    """The fused path is about as close to the fp32 reference as the bf16-autocast reference is, or closer."""
    f, r = _errors(fused, ref32), _errors(ref16, ref32)
    assert torch.isfinite(fused).all(), what
    assert f[1] <= rel_factor * r[1] and f[0] <= 2.0 * r[0], f"{what}: fused vs fp32 (max, relative) {f}, autocast vs fp32 {r}"


def _fp32(fn):
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast("cuda", enabled=False):
            return fn()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _net(merge="none", registers=2, layers=3, seed=0, **kw):
    from ndm_gym.robots.g1 import kinematics
    from ndm_gym.worldmodels.rigidformer import RigidFormerNet

    torch.manual_seed(seed)
    net = RigidFormerNet(kinematics("cpu"), 6, 1, layers=layers, registers=registers, merge=merge, **kw).to(DEV)
    with torch.no_grad():  # the heads, FiLM and the tree bias start at zero, the norm's weight at one; give every path a signal
        for m in [net.root_head, net.joint_head] + [b.film for b in net.blocks]:
            m.weight.normal_(0.0, 0.05)
            m.bias.normal_(0.0, 0.05)
        net.rel_bias.normal_(0.0, 0.3)
        net.head_norm.weight.uniform_(0.5, 1.5)
        if merge != "none":
            net.unmerge_emb.normal_(0.0, 0.5)
    return net


def _features(net, n, g):
    """The tokens' features on the two read-out layers, of varied norms, and an output gradient."""
    T, D = net.n_tok + net.n_reg, net.embed.weight.shape[0]
    hs = [torch.randn(n, T, D, device=DEV, generator=g) * (1 + 2 * torch.rand(n, T, 1, device=DEV, generator=g)) for _ in range(2)]
    return hs[0], hs[1], torch.randn(n, net.out_dim, device=DEV, generator=g)


def _readout_grads(fn, h0, h1, dy):
    a, b = h0.clone().requires_grad_(True), h1.clone().requires_grad_(True)
    y = fn(a, b)
    y.float().backward(dy)
    return y.detach().float(), a.grad, b.grad


def _check_readout(net, n, tables, what):
    from ndm_gym.kernels.rf_head import rf_readout

    net.requires_grad_(False)
    h0, h1, dy = _features(net, n, torch.Generator(device=DEV).manual_seed(n))
    r32 = _fp32(lambda: _readout_grads(net._readout, h0, h1, dy))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r16 = _readout_grads(net._readout, h0, h1, dy)
        fused = [_readout_grads(lambda a, b: rf_readout(net, a, b, tables), h0, h1, dy) for _ in range(2)]
    for name, a, b, b2, c in zip(("y", "dh0", "dh1"), r16, *fused, r32):
        _assert_at_bf16_rounding(b, a, c, f"{what} n {n}: {name}")
        assert torch.equal(b, b2), f"{what} n {n}: {name} differs between two runs"


@GPU
@pytest.mark.parametrize("merge,registers,layers,token_rows", [(*NETS[0], None), (*NETS[1], None), (*NETS[1], False), (*NETS[2], None),
                                                               (*NETS[2], False)])  # fmt: skip
@pytest.mark.parametrize("n", [1, 7, 333, 2048])
def test_readout_matches_reference(merge, registers, layers, token_rows, n):
    """The output and both gradients, twice (the same bits): a body per token, and merged tokens, read out from the
    tokens' rows (the default) or per body, whose bodies' gradients are summed per token; a register's gradient is zero."""
    from ndm_gym.kernels.rf_head import head_tables, rf_readout

    net = _net(merge, registers, layers)
    tables = head_tables(net, token_rows=token_rows)
    assert tables["token_rows"] == (merge != "none" and token_rows is None)
    _check_readout(net, n, tables, f"merge {merge} token_rows {token_rows}")
    h0, h1, dy = _features(net, n, torch.Generator(device=DEV).manual_seed(1))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, d0, d1 = _readout_grads(lambda a, b: rf_readout(net, a, b, tables), h0, h1, dy)
    assert not d0[:, net.n_tok :].any() and not d1[:, net.n_tok :].any()


@GPU
@pytest.mark.parametrize("kw", [dict(block_m=128, token_rows=False), dict(block_m=32, chunk=16, token_rows=False),
                                dict(bwd_block_m=64, token_rows=False), dict(bwd_chunk=16), dict(tok_block_m=64), dict(chunk=16, bwd_chunk=16)],
                         ids=lambda kw: "_".join(f"{k}{v}" for k, v in kw.items()))  # fmt: skip
def test_readout_knobs(kw):
    """Other rows per tile and other chunks: the same function. The kernels per body (another chunk of the backward pass
    leaves only them), then the token rows' in tiles of 64 rows and in chunks of 16 columns."""
    from ndm_gym.kernels.rf_head import head_tables

    net = _net("joints", 2, 2)
    tables = head_tables(net, **kw)
    assert tables["token_rows"] == ("token_rows" not in kw and kw.get("bwd_chunk", 32) == kw.get("chunk", 32))
    _check_readout(net, 131, tables, f"knobs {kw}")


@GPU
@pytest.mark.parametrize("merge,registers,layers", NETS[:2])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("hidden", [None, 128])
def test_network_matches_reference(merge, registers, layers, compiled, hidden):
    """RigidFormerNet with the fused blocks and the fused read-out, frozen (the policy's BPTT: the blocks' tensors kept,
    the read-out's kernels keep nothing), against the default network in fp32 and under autocast: the output and the
    input's gradient, eager and compiled; the read-out's own width (--rf_readout_hidden 128) too."""
    ref = _net(merge, registers, layers, readout_hidden=hidden)
    fused = _net(merge, registers, layers, fused_train=True, fused_readout=True, checkpoint="frozen_readout", readout_hidden=hidden)
    fused.load_state_dict(ref.state_dict())
    n = 333
    g = torch.Generator(device=DEV).manual_seed(3)
    pos = (2 * torch.rand(n, 3 * ref.n_body * max(ref.n_rot_pts, 1), device=DEV, generator=g) - 1) / 0.1
    x = torch.cat((torch.randn(n, ref.in_dim, device=DEV, generator=g), pos), 1)
    dy = torch.randn(n, ref.out_dim, device=DEV, generator=g)
    for net in (ref, fused):
        net.requires_grad_(False)

    def run(fn):
        xi = x.clone().requires_grad_(True)
        y = fn(xi)
        y.float().backward(dy)
        return y.detach().float(), xi.grad

    out32 = _fp32(lambda: run(ref))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out16 = run(ref)
        out = run(torch.compile(fused) if compiled else fused)
    for name, a, b, c in zip(("y", "x"), out16, out, out32):
        _assert_at_bf16_rounding(b, a, c, f"network merge {merge} compiled {compiled}: {name}")


@GPU
def test_trained_parameters_run_the_default_readout():
    """With parameters that train (the world-model fit) and in fp32 passes the option changes nothing: the output and
    every gradient equal those of the network without it bit for bit."""
    g = torch.Generator(device=DEV).manual_seed(5)
    out = []
    for fused_readout in (False, True):
        net = _net("joints", 2, 2, fused_train=True, fused_readout=fused_readout)
        if not out:
            pos = (2 * torch.rand(65, 3 * net.n_body * max(net.n_rot_pts, 1), device=DEV, generator=g) - 1) / 0.1
            x = torch.cat((torch.randn(65, net.in_dim, device=DEV, generator=g), pos), 1)
            dy = torch.randn(65, net.out_dim, device=DEV, generator=g)
        res = {}
        for amp in (True, False):
            for p in net.parameters():
                p.grad = None
            xi = x.clone().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                y = net(xi)
            y.float().backward(dy)
            res |= {f"{amp} y": y.detach(), f"{amp} x": xi.grad} | {f"{amp} {n}": p.grad.clone() for n, p in net.named_parameters()}
        out.append(res)
    for name, a in out[0].items():
        assert torch.equal(out[1][name], a), name


@GPU
@pytest.mark.parametrize("merge,registers,layers", NETS[:2])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_fold_heads_in_pytorch_match_reference(merge, registers, layers, frozen, compiled):
    """--rf_readout_fold_heads: the read-out in PyTorch through the products of the heads with the SwiGLU's output
    projection, with the parameters trained (the world-model fit) and frozen, against the default network in fp32 and
    under autocast (compiled, the autocast reference compiled too): the output and the gradients of the input and
    (trained) of every parameter, eager and compiled."""
    if compiled:
        torch._dynamo.reset()  # both compiled here, not by an earlier test's cache (its recompilation limit)
    ref = _net(merge, registers, layers)
    fold = _net(merge, registers, layers, readout_fold_heads=True)
    fold.load_state_dict(ref.state_dict())
    n = 333
    g = torch.Generator(device=DEV).manual_seed(9)
    pos = (2 * torch.rand(n, 3 * ref.n_body * max(ref.n_rot_pts, 1), device=DEV, generator=g) - 1) / 0.1
    x = torch.cat((torch.randn(n, ref.in_dim, device=DEV, generator=g), pos), 1)
    dy = torch.randn(n, ref.out_dim, device=DEV, generator=g)
    for net in (ref, fold):
        net.requires_grad_(not frozen)

    def run(net, fn):
        xi = x.clone().requires_grad_(True)
        for p in net.parameters():
            p.grad = None
        y = fn(xi)
        y.float().backward(dy)
        return [y.detach().float(), xi.grad] + ([p.grad for p in net.parameters()] if not frozen else [])

    out32 = _fp32(lambda: run(ref, ref))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out16 = run(ref, torch.compile(ref) if compiled else ref)
        out = run(fold, torch.compile(fold) if compiled else fold)
    names = ["y", "x"] + ([n for n, _ in ref.named_parameters()] if not frozen else [])
    for name, a, b, c in zip(names, out16, out, out32):
        _assert_at_bf16_rounding(b, a, c, f"fold heads merge {merge} frozen {frozen} compiled {compiled}: {name}")


@GPU
def test_compiled_network_dispatch():
    """Traced by torch.compile, a frozen network with the option (the blocks' tensors kept, as --rf_bptt_keep_blocks: no
    checkpoint around the trunk) calls the read-out's kernel under bf16 autocast, and the default read-out when its
    parameters train or without autocast."""
    net = _net("joints", 2, 2, fused_train=True, fused_readout=True, checkpoint="frozen_readout")
    pos = (2 * torch.rand(65, 3 * net.n_body * max(net.n_rot_pts, 1), device=DEV) - 1) / 0.1
    x = torch.cat((torch.randn(65, net.in_dim, device=DEV), pos), 1)
    for frozen, amp, fused in ((True, True, True), (False, True, False), (True, False, False)):
        net.requires_grad_(not frozen)
        torch._dynamo.reset()
        ops = set()

        def backend(gm, _):
            ops.update(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
            return gm.forward

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            torch.compile(net, backend=backend)(x)
        assert any("rf_head_tok_fwd" in o for o in ops) == fused, (frozen, amp, sorted(ops)[:20])  # merged tokens: from the tokens' rows


def _ptok_net(merge="joints", registers=2, layers=2, root_out=12, joint_out=2, hidden=128, seed=0, dev="cpu", **kw):
    """A network with the read-out per token (LAFAN1's SuperTrack-RF configuration by default), its zero heads and the norm's
    weight given values."""
    from ndm_gym.robots.g1 import kinematics
    from ndm_gym.worldmodels.rigidformer import RigidFormerNet

    torch.manual_seed(seed)
    net = RigidFormerNet(kinematics("cpu"), root_out, joint_out, layers=layers, registers=registers, merge=merge, readout_per_token=True,
                         readout_hidden=hidden, **kw).to(dev)  # fmt: skip
    with torch.no_grad():
        for m in [net.root_head] + [b.film for b in net.blocks]:
            m.weight.normal_(0.0, 0.05)
            m.bias.normal_(0.0, 0.05)
        net.body_head_w.normal_(0.0, 0.05)
        net.body_head_b.normal_(0.0, 0.05)
        net.rel_bias.normal_(0.0, 0.3)
        net.head_norm.weight.uniform_(0.5, 1.5)
        net.head_w12.bias.normal_(0.0, 0.5)  # the SwiGLU's biases enter the norm's backward pass
    return net


def _mirror(net, tables, tensors, h0, h1, dy=None):
    """``_head_ptok_fwd_kernel`` (and with dy, ``_head_ptok_bwd_kernel``) written apart in PyTorch from the tensors that
    ``pack_ptok_head`` makes, chunk by chunk as the kernels run them, in the tensors' dtype, without the products' rounding
    to bf16 (``pack_ptok_head(work, out)`` in fp64 gives it exact tensors)."""
    dest, hnw, hw12, hb12, hm3, bout, hm3t = tensors
    N, T, D, eps = h0.shape[0], dest.shape[0], h0.shape[-1], net.head_norm.eps
    r = (((h0 * h0).sum(-1) + (h1 * h1).sum(-1)) / (2 * D) + eps).rsqrt().unsqueeze(-1)
    xa, xb = h0 * r * hnw[:D], h1 * r * hnw[D:]
    out = bout.unsqueeze(0).repeat(N, 1, 1)
    chunks = []
    for j in range(hw12.shape[0]):
        w = hw12[j]
        u = xa @ w[0] + xb @ w[1] + hb12[j, 0]
        z = xa @ w[2] + xb @ w[3] + hb12[j, 1]
        chunks.append((u, z))
        out = out + torch.einsum("ntc,tco->nto", u * z * torch.sigmoid(z), hm3[j])
    y = h0.new_zeros(N, tables["out_size"])
    for t, o in (dest >= 0).nonzero().tolist():
        y[:, int(dest[t, o])] = out[:, t, o]
    if dy is None:
        return y
    g = torch.stack([dy[:, int(dest[t, o])] if dest[t, o] >= 0 else dy.new_zeros(N) for t in range(T) for o in range(dest.shape[1])], 1)
    dout = g.view(N, T, -1)
    acc0, acc1, ydy = torch.zeros_like(h0), torch.zeros_like(h0), h0.new_zeros(N, T)
    for j, (u, z) in enumerate(chunks):
        w, sg = hw12[j], torch.sigmoid(z)
        ds = torch.einsum("nto,toc->ntc", dout, hm3t[j])
        du, dz = ds * z * sg, ds * u * sg * (1 + z * (1 - sg))
        ydy += ((u - hb12[j, 0]) * du + (z - hb12[j, 1]) * dz).sum(-1)
        acc0 = acc0 + du @ w[0].t() + dz @ w[2].t()
        acc1 = acc1 + du @ w[1].t() + dz @ w[3].t()
    k = r * r * (ydy / (2 * D)).unsqueeze(-1)
    return y, r * hnw[:D] * acc0 - h0 * k, r * hnw[D:] * acc1 - h1 * k


@pytest.mark.parametrize("merge,registers,root_out,joint_out,hidden", [("joints", 2, 12, 2, 128), ("joints", 2, 6, 1, 128), ("distal", 8, 12, 2, 64),
                                                                        ("coincident", 12, 12, 2, 256)])  # fmt: skip
def test_ptok_algebra_in_fp64(merge, registers, root_out, joint_out, hidden):
    """The tables and the packed parameters of the per-token read-out's kernels (``ptok_tables``, ``pack_ptok_head``) on the
    CPU: the kernels' arithmetic written apart in fp64 gives the network's read-out (fp64) and its gradients of the tokens'
    features (autograd) to rounding, a register's gradient zero; the packed bf16 tensors are the fp64 ones rounded."""
    from ndm_gym.kernels.rf_head import pack_ptok_head, ptok_tables

    net = _ptok_net(merge, registers, root_out=root_out, joint_out=joint_out, hidden=hidden)
    tables = ptok_tables(net)
    tensors = pack_ptok_head(net, tables)
    net = net.double()
    exact = pack_ptok_head(net, tables, work=torch.float64, out=torch.float64)
    assert [t.dtype for t in tensors[2:]] == [torch.bfloat16, torch.float32, torch.bfloat16, torch.float32, torch.bfloat16]
    for a, b in zip(tensors[1:], exact[1:]):
        torch.testing.assert_close(a.double(), b, rtol=6e-3, atol=1e-6)
    T, D = net.n_tok + net.n_reg, net.embed.weight.shape[0]
    g = torch.Generator().manual_seed(7)
    h0, h1 = (torch.randn(5, T, D, generator=g, dtype=torch.float64) * (1 + 2 * torch.rand(5, T, 1, generator=g, dtype=torch.float64))
              for _ in range(2))  # fmt: skip
    dy = torch.randn(5, net.out_dim, generator=g, dtype=torch.float64)
    a, b = h0.clone().requires_grad_(True), h1.clone().requires_grad_(True)
    y = net._readout(a, b)
    d0, d1 = torch.autograd.grad((y * dy).sum(), (a, b))
    ym, m0, m1 = _mirror(net, tables, exact, h0, h1, dy)
    for name, x, ref in (("y", ym, y), ("dh0", m0, d0), ("dh1", m1, d1)):
        torch.testing.assert_close(x, ref.detach(), rtol=1e-10, atol=1e-11 * float(ref.detach().abs().max()), msg=name)
    assert not m0[:, net.n_tok :].any() and not m1[:, net.n_tok :].any() and not d0[:, net.n_tok :].any()
    # every column of y is written once, by the token of its body
    dest = tables["dest"]
    assert sorted(dest[dest >= 0].tolist()) == list(range(net.out_dim)) and (dest[net.n_tok :] == -1).all()


@pytest.mark.parametrize("merge,registers,root_out,joint_out,hidden", [("joints", 2, 12, 2, 128), ("joints", 2, 6, 1, 128), ("distal", 8, 12, 2, 64)])
def test_ptok_folded_heads_in_fp64(merge, registers, root_out, joint_out, hidden):
    """--rf_readout_fold_heads with the read-out per token: the read-out in PyTorch through one matrix per token against the
    read-out without it (fp64, CPU): the output, both gradients of the tokens' features and the gradient of every parameter."""
    nets = [_ptok_net(merge, registers, root_out=root_out, joint_out=joint_out, hidden=hidden, readout_fold_heads=f).double() for f in (False, True)]
    nets[1].load_state_dict(nets[0].state_dict())
    g = torch.Generator().manual_seed(9)
    h = [torch.randn(4, nets[0].n_tok + nets[0].n_reg, nets[0].embed.weight.shape[0], generator=g, dtype=torch.float64) for _ in range(2)]
    dy = torch.randn(4, nets[0].out_dim, generator=g, dtype=torch.float64)
    out = []
    for net in nets:
        a, b = (x.clone().requires_grad_(True) for x in h)
        y = net._readout(a, b)
        names = [n for n, _ in net.named_parameters()]
        grads = torch.autograd.grad((y * dy).sum(), [a, b] + [p for _, p in net.named_parameters()], allow_unused=True)
        out.append(dict(zip(["y", "dh0", "dh1"] + names, [y.detach(), *grads])))
    assert out[0].keys() == out[1].keys()
    used = 0
    for name, x in out[0].items():
        assert (x is None) == (out[1][name] is None), name
        if x is not None:
            used += 1
            torch.testing.assert_close(out[1][name], x, rtol=1e-9, atol=1e-10 * float(x.abs().max()) + 1e-14, msg=name)
    assert used > 10 and bool(out[0]["body_head_w"].abs().max() > 0)


@GPU
@pytest.mark.parametrize("merge,registers", [("joints", 2), ("distal", 8)])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_ptok_fold_heads_match_reference(merge, registers, frozen, compiled):
    """--rf_readout_fold_heads with the read-out per token, with the parameters trained (the world-model fit) and frozen, against
    the read-out without it in fp32 and under autocast (compiled, the autocast reference compiled too): the output and the
    gradients of the input and (trained) of every parameter."""
    if compiled:
        torch._dynamo.reset()
    ref = _ptok_net(merge, registers, dev=DEV)
    fold = _ptok_net(merge, registers, readout_fold_heads=True, dev=DEV)
    fold.load_state_dict(ref.state_dict())
    n = 333
    g = torch.Generator(device=DEV).manual_seed(9)
    pos = (2 * torch.rand(n, 3 * ref.n_body * max(ref.n_rot_pts, 1), device=DEV, generator=g) - 1) / 0.1
    x = torch.cat((torch.randn(n, ref.in_dim, device=DEV, generator=g), pos), 1)
    dy = torch.randn(n, ref.out_dim, device=DEV, generator=g)
    for net in (ref, fold):
        net.requires_grad_(not frozen)

    def run(net, fn):
        xi = x.clone().requires_grad_(True)
        for p in net.parameters():
            p.grad = None
        y = fn(xi)
        y.float().backward(dy)
        return [y.detach().float(), xi.grad] + ([p.grad for p in net.parameters()] if not frozen else [])

    out32 = _fp32(lambda: run(ref, ref))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out16 = run(ref, torch.compile(ref) if compiled else ref)
        out = run(fold, torch.compile(fold) if compiled else fold)
    names = ["y", "x"] + ([n for n, _ in ref.named_parameters()] if not frozen else [])
    for name, a, b, c in zip(names, out16, out, out32):
        if c is not None:
            _assert_at_bf16_rounding(b, a, c, f"per-token fold {merge} frozen {frozen} compiled {compiled}: {name}")


def test_ptok_refusals_and_flags():
    """The per-token read-out's kernels refuse the shapes they do not serve, and the default read-out's tables refuse the
    per-token network; the flags reach the network; the default network is the one without the kernels."""
    from ndm_gym.kernels.rf_head import PTOK_CFG, head_tables, ptok_tables
    from ndm_gym.worldmodels.rigidformer import rigidformer_kwargs

    net = _ptok_net()
    tables = ptok_tables(net)
    assert tables["per_token"] and tables["out_size"] == net.out_dim and len(tables["config"]) == 2 * len(PTOK_CFG)
    for bad in (dict(block_m=32), dict(block_m=48), dict(block_m=256), dict(chunk=8), dict(chunk=48), dict(chunk=64)):
        with pytest.raises(ValueError, match="fused per-token read-out"):
            ptok_tables(net, **bad)
    with pytest.raises(ValueError, match="own tables"):
        head_tables(net)
    with pytest.raises(ValueError, match="fused per-token read-out"):
        ptok_tables(_ptok_net(hidden=72))  # not a multiple of the chunk
    with pytest.raises(ValueError, match="fused per-token read-out"):
        ptok_tables(_ptok_net("distal", 2))  # 24 + 2 tokens
    a = dict(wm_backbone="rigidformer", wm_hidden=[2048, 2048, 2048], wm_act="silu", wm_no_ln=False, rf_dim=128, rf_layers=2, rf_heads=4,
             rf_registers=2, rf_no_tree_bias=False, rf_no_rope=False, amp="bf16", rf_merge="joints", rf_fused_train=True,
             rf_readout_per_token=True, rf_readout_hidden=128)  # fmt: skip
    kw = rigidformer_kwargs({**a, "rf_fused_readout": True})
    assert kw["readout_per_token"] and kw["fused_readout"] and kw["readout_hidden"] == 128
    assert rigidformer_kwargs(a)["fused_readout"] is False
    plain = _ptok_net()
    assert not plain.fused_readout and not plain._fused_readout_now()


@GPU
@pytest.mark.parametrize("merge,registers,root_out,joint_out,hidden", [("joints", 2, 12, 2, 128), ("joints", 2, 6, 1, 128), ("distal", 8, 12, 2, 64),
                                                                        ("joints", 2, 12, 2, 320)])  # fmt: skip
@pytest.mark.parametrize("n", [1, 7, 333, 2048])
def test_ptok_readout_matches_reference(merge, registers, root_out, joint_out, hidden, n):
    """The per-token read-out's kernels against ``_readout`` as the world models run it: the output and both gradients
    (twice the same bits), a register's gradient zero."""
    from ndm_gym.kernels.rf_head import ptok_tables, rf_readout

    net = _ptok_net(merge, registers, root_out=root_out, joint_out=joint_out, hidden=hidden, dev=DEV)
    tables = ptok_tables(net)
    _check_readout(net, n, tables, f"per token {merge} {root_out} {joint_out} {hidden}")
    h0, h1, dy = _features(net, n, torch.Generator(device=DEV).manual_seed(1))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, d0, d1 = _readout_grads(lambda a, b: rf_readout(net, a, b, tables), h0, h1, dy)
    assert not d0[:, net.n_tok :].any() and not d1[:, net.n_tok :].any()


@GPU
@pytest.mark.parametrize("kw", [dict(block_m=128), dict(chunk=32), dict(block_m=128, chunk=32, warps=4), dict(warps=2, bwd_warps=8, bwd_maxnreg=128)],
                         ids=lambda kw: "_".join(f"{k}{v}" for k, v in kw.items()))  # fmt: skip
def test_ptok_readout_knobs(kw):
    """Other rows per tile, chunks and warps: the same function."""
    from ndm_gym.kernels.rf_head import ptok_tables

    net = _ptok_net(dev=DEV)
    _check_readout(net, 131, ptok_tables(net, **kw), f"per token knobs {kw}")


@GPU
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("merge,registers,root_out,joint_out", [("joints", 2, 12, 2), ("distal", 8, 6, 1)])
def test_ptok_network_matches_reference(merge, registers, root_out, joint_out, compiled):
    """RigidFormerNet with the read-out per token, the fused blocks and the kernels, frozen (the policy's BPTT), against the
    default network in fp32 and under autocast: the output and the input's gradient, eager and compiled."""
    kw = dict(root_out=root_out, joint_out=joint_out, dev=DEV)
    ref = _ptok_net(merge, registers, **kw)
    fused = _ptok_net(merge, registers, fused_train=True, fused_readout=True, checkpoint="frozen_readout", **kw)
    fused.load_state_dict(ref.state_dict())
    n = 333
    g = torch.Generator(device=DEV).manual_seed(3)
    pos = (2 * torch.rand(n, 3 * ref.n_body * max(ref.n_rot_pts, 1), device=DEV, generator=g) - 1) / 0.1
    x = torch.cat((torch.randn(n, ref.in_dim, device=DEV, generator=g), pos), 1)
    dy = torch.randn(n, ref.out_dim, device=DEV, generator=g)
    for net in (ref, fused):
        net.requires_grad_(False)

    def run(fn):
        xi = x.clone().requires_grad_(True)
        y = fn(xi)
        y.float().backward(dy)
        return y.detach().float(), xi.grad

    out32 = _fp32(lambda: run(ref))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out16 = run(ref)
        out = run(torch.compile(fused) if compiled else fused)
    for name, a, b, c in zip(("y", "x"), out16, out, out32):
        _assert_at_bf16_rounding(b, a, c, f"per-token network {merge} compiled {compiled}: {name}")


@GPU
def test_ptok_trained_parameters_run_the_default_readout():
    """With parameters that train (the world-model fit) and in fp32 passes the kernels do not run: the output and every
    gradient equal those of the network without the option bit for bit."""
    g = torch.Generator(device=DEV).manual_seed(5)
    out = []
    for fused_readout in (False, True):
        net = _ptok_net(fused_train=True, fused_readout=fused_readout, dev=DEV)
        if not out:
            pos = (2 * torch.rand(65, 3 * net.n_body * max(net.n_rot_pts, 1), device=DEV, generator=g) - 1) / 0.1
            x = torch.cat((torch.randn(65, net.in_dim, device=DEV, generator=g), pos), 1)
            dy = torch.randn(65, net.out_dim, device=DEV, generator=g)
        res = {}
        for amp in (True, False):
            for p in net.parameters():
                p.grad = None
            xi = x.clone().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                y = net(xi)
            y.float().backward(dy)
            res |= {f"{amp} y": y.detach(), f"{amp} x": xi.grad} | {f"{amp} {n}": p.grad.clone() for n, p in net.named_parameters()}
        out.append(res)
    for name, a in out[0].items():
        assert torch.equal(out[1][name], a), name


@GPU
def test_ptok_compiled_network_dispatch():
    """Traced by torch.compile, a frozen network with the option calls the per-token read-out's kernel under bf16 autocast,
    and the read-out in PyTorch when its parameters train or without autocast."""
    net = _ptok_net(fused_train=True, fused_readout=True, checkpoint="frozen_readout", dev=DEV)
    pos = (2 * torch.rand(65, 3 * net.n_body * max(net.n_rot_pts, 1), device=DEV) - 1) / 0.1
    x = torch.cat((torch.randn(65, net.in_dim, device=DEV), pos), 1)
    for frozen, amp, fused in ((True, True, True), (False, True, False), (True, False, False)):
        net.requires_grad_(not frozen)
        torch._dynamo.reset()
        ops = set()

        def backend(gm, _):
            ops.update(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
            return gm.forward

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            torch.compile(net, backend=backend)(x)
        assert any("rf_head_ptok_fwd" in o for o in ops) == fused, (frozen, amp, sorted(ops)[:20])


def test_flag_mapping_and_refusals():
    """--rf_fused_readout reaches RigidFormerNet; it is refused without --rf_fused_train; the kernels refuse the shapes
    they do not serve (a SwiGLU width that is not a multiple of the chunks, a tile that is not whole environments; the
    read-out from the tokens' rows without merged tokens, with two chunk sizes, in tiles that are not whole
    environments)."""
    from ndm_gym.kernels.rf_head import HEAD_CFG, TOK_CFG, head_tables
    from ndm_gym.robots.g1 import kinematics
    from ndm_gym.worldmodels.rigidformer import RigidFormerNet, rigidformer_kwargs

    a = dict(wm_backbone="rigidformer", wm_hidden=[2048, 2048, 2048], wm_act="silu", wm_no_ln=False, rf_dim=128, rf_layers=3, rf_heads=4,
             rf_registers=2, rf_no_tree_bias=False, rf_no_rope=False, amp="bf16")  # fmt: skip
    assert rigidformer_kwargs(a)["fused_readout"] is False
    assert rigidformer_kwargs({**a, "rf_fused_train": True, "rf_fused_readout": True})["fused_readout"] is True
    with pytest.raises(ValueError, match="rf_fused_train"):
        rigidformer_kwargs({**a, "rf_fused_readout": True})
    with pytest.raises(ValueError, match="fused_train"):
        RigidFormerNet(kinematics("cpu"), 6, 1, fused_readout=True)
    net = RigidFormerNet(kinematics("cpu"), 6, 1)
    assert not net.fused_readout and not net._fused_readout_now()
    tables = head_tables(net)
    assert tables["out_size"] == net.out_dim and len(tables["config"]) == 2 * len(HEAD_CFG)
    for bad in (dict(block_m=48), dict(bwd_block_m=16), dict(block_m=256), dict(chunk=48), dict(bwd_chunk=8), dict(bwd_chunk=128)):
        with pytest.raises(ValueError, match="fused read-out"):
            head_tables(net, **bad)
    # merged tokens are read out from the tokens' rows where the shapes allow it; asked for where they do not, it is refused
    assert not tables["token_rows"]
    merged = RigidFormerNet(kinematics("cpu"), 6, 1, layers=2, merge="joints")
    tables = head_tables(merged)
    assert tables["token_rows"] and len(tables["tok_config"]) == 2 * len(TOK_CFG) and not head_tables(merged, bwd_chunk=16)["token_rows"]
    for n, bad in ((net, {}), (merged, dict(bwd_chunk=16)), (merged, dict(tok_block_m=48)), (merged, dict(tok_block_m=256))):
        with pytest.raises(ValueError, match="read-out from the tokens' rows"):
            head_tables(n, token_rows=True, **bad)
