"""Spatial guidance for Shape-Aware. No image truth or current query in projection."""
import math
import numpy as np
import torch

TIMES = (981, 961, *range(961, 0, -20))
AGES = tuple(range(0,1201,200))
FAMILIES = ('straight', 'ellipse', 'two_ellipses', 'interior')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def make_plan(rows):
    groups = {'train': {}, 'validation': {}}
    ids = set()
    for row in rows:
        group = groups[row['split']].setdefault(row['source_id'], {})
        require(row['family'] not in group and row['id'] not in ids, 'Duplicate pair')
        group[row['family']] = row['id']
        ids.add(row['id'])
    require([len(g) for g in groups.values()] == [356, 21] and
            all(set(group) == set(FAMILIES) for g in groups.values() for group in g.values()) and
            len({r['image_id'] for r in rows}) == 377, 'Screened grouping differs')
    sources = sorted(groups['train'])
    order = np.random.default_rng(20261206)
    noise = np.random.default_rng(np.random.SeedSequence([20261206, 1]))
    train = []
    for _ in range(4800):
        source = sources[int(order.integers(356))]
        family = FAMILIES[int(order.integers(4))]
        train.append(dict(pair=groups['train'][source][family], index=int(order.integers(36)),
                          seed=int(noise.integers(0, 2**63-1))))
    val = []
    for i, pair in enumerate(sorted(p for g in groups['validation'].values() for p in g.values())):
        seed = 20261207+i
        val.append(dict(pair=pair, index=int(np.random.default_rng(seed).integers(36)), seed=seed))
    return dict(train=train, validation=val)


def sample_native(p, measured, bounds, visible):
    require(p.dtype == np.float64 and measured.dtype == visible.dtype == bool and
            p.ndim == 2 and p.shape == measured.shape and visible.shape == (512,512)
            and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 and
            (p[measured] == 1).all(), 'Native prior/support mismatch')
    r0,r1,c0,c1 = bounds
    require(r1 > r0 and c1 > c0 and all(type(n) == int for n in bounds), 'Invalid crop')
    centers = 2*np.arange(512)+1
    rows = r0+centers*(r1-r0)//1024
    cols = c0+centers*(c1-c0)//1024
    h,w = p.shape
    ok = ((rows>=0)&(rows<h))[:,None] & ((cols>=0)&(cols<w))[None,:]
    ix = np.ix_(rows.clip(0,h-1), cols.clip(0,w-1))
    require(np.array_equal(measured[ix]&ok, visible), 'Original support registration differs')
    out = np.where(ok, p[ix], 0.)
    out[visible] = 1.
    return out


def pool(x):
    return x.reshape(64,8,64,8).mean((1,3),dtype=np.float64)


def project(p, visible, repair):
    require(p.shape == visible.shape == repair.shape == (512,512) and
            visible.dtype == repair.dtype == bool and p.dtype == np.float64 and
            np.isfinite(p).all() and (p[visible]==1.).all() and p.min()>=0 and p.max()<=1,
            'Unregistered original inputs')
    b = repair & ~visible
    area = pool(b)
    q = pool(b*(1.-p))
    q[pool(visible)>0] = 0.
    require(((0<=q)&(q<=area)).all(), 'Attenuation bound')
    return q.astype(np.float32), area


def basis(t):
    x = max(0.,min(1.,(981-int(t))/680.))
    return [(1-x)**2, 2*x*(1-x), x*x]


def guided_pair(pair, q, theta, index):
    require(0<=index<51 and pair.dtype==torch.float16 and pair.shape==(2,4,64,64)
            and q.shape==(1,1,64,64) and theta.shape==(3,) and q.dtype==theta.dtype==torch.float32,
            'Bad denoiser interface')
    if index>=36:
        return pair
    u,c = pair.chunk(2)
    k = (theta*theta.new_tensor(basis(TIMES[index]))).sum()
    product = k*q
    raw = c.float()-product*(c.float()-u.float())
    edited = torch.where(product==0, c, raw.half())
    return torch.cat((u,edited))


class CastAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, c, weight):
        # The conditional tensor carries signed zero across protected cells.
        return torch.where(weight == 0, c, raw.half()).float()

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def objective(pair, q, theta, index, target, hidden, visible):
    require(0<=index<36 and pair.dtype==torch.float16 and target.dtype==torch.float32 and
            pair.shape==(2,4,64,64) and target.shape==(1,4,64,64) and
            q.shape==visible.shape==hidden.shape==(1,1,64,64), 'Training frame')
    u,c = pair.detach().chunk(2)
    direction = c.float()-u.float()
    b = theta.new_tensor(basis(TIMES[index]))
    weight = (theta*b).sum()*q
    prediction = CastAdjoint.apply(c.float()-weight*direction,c,weight.detach())
    def parts(x):
        e = (x-target).square()
        h = (e*hidden).sum()/(4*hidden.sum())
        v = (e*visible).sum()/(4*visible.sum())
        return torch.stack([e.mean()+h+.5*v, e.mean(), h, v])
    losses = parts(prediction)
    with torch.no_grad():
        guided = parts((u+7.5*(prediction.half()-u)).float()) if u.is_cuda else None
        factor = 1./target.numel()+hidden/(4*hidden.sum())+visible/(8*visible.sum())
        derivative = (-2*(prediction-target)*direction*q*factor).sum()*b
        require(torch.equal(prediction.half().view(torch.int16),
                            guided_pair(pair,q,theta,index)[1:].view(torch.int16)), 'Prediction mismatch')
    return losses, derivative, guided


def select(records):
    require([r['step'] for r in records]==list(AGES) and
            all(r['count']==84 and all(math.isfinite(x) for x in r['mean']+r['theta'])
                and len(r['theta'])==3 and all(0<=x<=.5 for x in r['theta']) for r in records),
            'Incomplete nonfinite or unbounded age')
    eligible = [r for r in records if r['mean'][3]<=records[0]['mean'][3]]
    best = min(eligible, key=lambda r:(r['mean'][0], r['step']))
    reason = ('step_zero' if not best['step'] else 'zero_strength' if not any(best['theta'])
              else 'inactive_schedule' if any(np.dot(basis(t),best['theta'])==0 for t in TIMES[:36]) else None)
    return dict(eligible=[r['step'] for r in eligible], minimum_step=best['step'],
                selected_step=None if reason else best['step'], reason=reason, theta=best['theta'])
