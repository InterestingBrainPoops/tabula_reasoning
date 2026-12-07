"""Arithmetic world: tokenizer, problem generator, exact evaluator, answer parser, probes.

Numbers are written least-significant digit first ("LSB-first") in the token stream;
'~' marks a negative number. Display helpers reverse them back for humans.
"""
import random

TOKENS = ['<pad>', '<eos>', '<think>', '</think>'] + list('0123456789') + list('+-*/()=~, ')
V = len(TOKENS)
TID = {t: i for i, t in enumerate(TOKENS)}
PAD, EOS, THINK, ETHINK = 0, 1, 2, 3
DIGIT0 = 4  # ids 4..13 are digits
NEG = TID['~']
OPS = '+-*/'
PREC = {'+': 1, '-': 1, '*': 2, '/': 2}


def is_digit_id(i):
    return DIGIT0 <= i < DIGIT0 + 10


def num_str(n):
    """integer -> LSB-first string, '~' prefix for negatives."""
    s = str(abs(n))[::-1]
    return ('~' + s) if n < 0 else s


def encode(s):
    """string over the char vocab -> token ids (special tokens not handled here)."""
    return [TID[c] for c in s]


def decode(ids):
    out = []
    for i in ids:
        if i == PAD:
            continue
        out.append(TOKENS[i])
    return ''.join(t if len(t) == 1 else f' {t} ' for t in out)


def human(s):
    """LSB-first text -> human text: reverse every digit run (keeps '~' as '-')."""
    out, i = [], 0
    while i < len(s):
        if s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            out.append(s[i:j][::-1])
            i = j
        elif s[i] == '~':
            out.append('(-)' if not (i + 1 < len(s) and s[i + 1].isdigit()) else '-')
            i += 1
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


# ---------------------------------------------------------------- expression trees
# tree: int  |  (op, left, right)

def evaluate(t):
    if isinstance(t, int):
        return t
    op, a, b = t
    x, y = evaluate(a), evaluate(b)
    if op == '+':
        return x + y
    if op == '-':
        return x - y
    if op == '*':
        return x * y
    if y == 0 or x % y:
        raise ValueError('inexact division')
    return x // y


def intermediates(t, acc=None):
    """values of all internal nodes (incl. root)."""
    if acc is None:
        acc = []
    if isinstance(t, int):
        return acc
    intermediates(t[1], acc)
    intermediates(t[2], acc)
    acc.append(evaluate(t))
    return acc


def n_ops(t):
    return 0 if isinstance(t, int) else 1 + n_ops(t[1]) + n_ops(t[2])


def render(t, lsb=True):
    """minimal-parenthesis infix rendering, standard precedence, left-assoc."""
    if isinstance(t, int):
        return num_str(t) if lsb else str(t)
    op, a, b = t
    p = PREC[op]
    sa, sb = render(a, lsb), render(b, lsb)
    if not isinstance(a, int) and PREC[a[0]] < p:
        sa = '(' + sa + ')'
    if not isinstance(b, int):
        pb = PREC[b[0]]
        if pb < p or (pb == p and not (op == b[0] and op in '+*')):
            sb = '(' + sb + ')'
    return sa + op + sb


def paren_depth(s):
    d = m = 0
    for c in s:
        if c == '(':
            d += 1
            m = max(m, d)
        elif c == ')':
            d -= 1
    return m


def parse(s):
    """parse an LSB-first infix string back to a tree (used for self-checks)."""
    pos = 0

    def peek():
        return s[pos] if pos < len(s) else ''

    def atom():
        nonlocal pos
        if peek() == '(':
            pos += 1
            v = expr()
            assert peek() == ')'
            pos += 1
            return v
        neg = False
        if peek() == '~':
            neg = True
            pos += 1
        j = pos
        while pos < len(s) and s[pos].isdigit():
            pos += 1
        assert pos > j, s
        v = int(s[j:pos][::-1])
        return -v if neg else v

    def term():
        nonlocal pos
        v = atom()
        while peek() in ('*', '/') and peek():
            op = peek()
            pos += 1
            v = (op, v, atom())
        return v

    def expr():
        nonlocal pos
        v = term()
        while peek() in ('+', '-') and peek():
            op = peek()
            pos += 1
            v = (op, v, term())
        return v

    t = expr()
    assert pos == len(s), (s, pos)
    return t


# ---------------------------------------------------------------- generator

def rand_num(rng, maxd, exact=False):
    k = maxd if exact else rng.randint(1, maxd)
    if k == 1:
        return rng.randint(0, 9)
    return rng.randint(10 ** (k - 1), 10 ** k - 1)


def divisors_upto(n, maxd, rng):
    n = abs(n)
    if n == 0:
        return []
    lim = 10 ** maxd - 1
    ds = [d for d in range(2, min(lim, n) + 1) if n % d == 0] if n <= 200000 else \
        [d for d in rng.sample(range(2, lim + 1), min(lim - 1, 300)) if n % d == 0]
    return ds


def gen_tree(rng, nops, maxd, ops, nested, exact=False):
    """random expression tree with nops operators."""
    if nops == 0:
        return rand_num(rng, maxd, exact)
    if nested:
        k = rng.randint(0, nops - 1)
    else:  # flat chain: left-deep tree in *rendered* order; precedence makes structure
        return None
    op = rng.choice(ops)
    left = gen_tree(rng, k, maxd, ops, nested, exact)
    if op == '/':
        lv = evaluate(left)
        ds = divisors_upto(lv, maxd, rng) if nops - 1 - k == 0 else []
        if ds:
            return ('/', left, rng.choice(ds))
        op = rng.choice([o for o in ops if o != '/'] or ['+'])
    right = gen_tree(rng, nops - 1 - k, maxd, ops, nested, exact)
    return (op, left, right)


def gen_flat(rng, nops, maxd, ops, exact=False):
    """flat chain a o b o c ... with exact divisions, built as a precedence tree."""
    terms, addops = [], []
    cur = rand_num(rng, maxd, exact)
    for _ in range(nops):
        op = rng.choice(ops)
        if op in '+-':
            terms.append(cur)
            addops.append(op)
            cur = rand_num(rng, maxd, exact)
        elif op == '*':
            cur = ('*', cur, rand_num(rng, maxd, exact))
        else:
            ds = divisors_upto(evaluate(cur), maxd, rng)
            if ds:
                cur = ('/', cur, rng.choice(ds))
            else:
                cur = ('*', cur, rand_num(rng, maxd, exact))
    terms.append(cur)
    t = terms[0]
    for op, x in zip(addops, terms[1:]):
        t = (op, t, x)
    return t


def gen_deep(rng, d, maxd):
    """expression whose rendering has paren depth exactly d (2 ops per level)."""
    if d == 0:
        return gen_flat(rng, rng.randint(0, 1), maxd, '+-*')
    inner = gen_deep(rng, d - 1, maxd)
    a = rand_num(rng, maxd)
    s = (rng.choice('+-'), inner, a) if rng.random() < 0.5 else (rng.choice('+-'), a, inner)
    b = rand_num(rng, maxd)
    r = rng.random()
    if r < 0.4:
        return ('*', s, b)
    if r < 0.8:
        return ('*', b, s)
    return ('-', b, s)


def leaves(t, acc=None):
    """operand values, left to right."""
    if acc is None:
        acc = []
    if isinstance(t, int):
        acc.append(t)
    else:
        leaves(t[1], acc)
        leaves(t[2], acc)
    return acc


def problem_of(t):
    s = render(t)
    return dict(expr=s, value=evaluate(t), tree=t, nops=n_ops(t), depth=paren_depth(s))


def has_carry(a, b):
    """a+b (both >= 0) needs a carry in some column."""
    c = 0
    while a or b:
        c = 1 if a % 10 + b % 10 + c >= 10 else 0
        if c:
            return True
        a //= 10
        b //= 10
    return False


def has_borrow(a, b):
    """|a-b| (both >= 0) needs a borrow in some column (larger minus smaller)."""
    x, y = max(a, b), min(a, b)
    while y:
        if x % 10 < y % 10:
            return True
        x //= 10
        y //= 10
    return False


def max_abs_intermediate(t):
    vals = intermediates(t)
    return max([abs(v) for v in vals] + [abs(evaluate(t))])


def make_problem(rng, spec):
    """spec: dict(ops=(lo,hi), digits=int, opset=str, nested=prob, depth=(lo,hi)|None,
    exact=bool, bound=int). Returns dict(expr, value, tree, inter)."""
    if spec.get('enum'):
        return dict(rng.choice(enum_problems(spec['enum'])))
    lo, hi = spec['ops']
    bound = spec.get('bound', 10 ** 6)
    depth = spec.get('depth')
    for _ in range(400):
        k = rng.randint(lo, hi)
        nested = rng.random() < spec.get('nested', 0.0)
        try:
            if spec.get('deep'):
                t = gen_deep(rng, rng.randint(*depth), spec['digits'])
            elif k == 0:
                t = rand_num(rng, spec['digits'], spec.get('exact', False))
            elif nested:
                t = gen_tree(rng, k, spec['digits'], spec['opset'], True, spec.get('exact', False))
            else:
                t = gen_flat(rng, k, spec['digits'], spec['opset'], spec.get('exact', False))
            v = evaluate(t)
        except ValueError:
            continue
        if max_abs_intermediate(t) > bound:
            continue
        if spec.get('full') and max(len(str(abs(x))) for x in leaves(t)) < spec['digits']:
            continue  # bridge list: at least one operand must have the full digit count
        s = render(t)
        if depth is not None and not (depth[0] <= paren_depth(s) <= depth[1]):
            continue
        return dict(expr=s, value=v, tree=t, nops=n_ops(t), depth=paren_depth(s))
    return None


# ---------------------------------------------------------------- curriculum levels
L = lambda ops, d, opset, nested=0.0, depth=None, name='', bound=10 ** 6: dict(
    ops=ops, digits=d, opset=opset, nested=nested, depth=depth, name=name, bound=bound)

LEVELS = [
    # v5 eased curriculum: no-carry / small-result steps inserted after the preflight showed
    # every fast run stalling at 'a+b 1d'
    L((0, 0), 1, '+', name='copy 1-digit'),
    L((1, 1), 1, '+', name='a+b 1d no carry', bound=9),
    L((1, 1), 1, '+', name='a+b 1d'),
    L((1, 1), 1, '-', name='a-b 1d'),
    L((1, 1), 1, '+-', name='a+-b 1d'),
    L((1, 1), 1, '*', name='a*b 1d'),
    L((1, 1), 1, '+-*', name='a+-*b 1d'),
    L((1, 1), 2, '+-', name='a+-b 2d small', bound=99),
    L((0, 1), 2, '+-', name='a+-b 2d'),
    L((2, 2), 1, '+-', name='3 terms 1d +-'),
    L((2, 2), 1, '+-*', name='3 terms 1d'),
    L((1, 1), 2, '+-*', name='a+-*b 2d'),
    L((2, 2), 2, '+-*', name='3 terms 2d'),
    L((1, 2), 2, '+-*/', name='with / 2d'),
    L((3, 3), 2, '+-*/', name='4 terms 2d'),
    L((2, 3), 2, '+-*/', 0.6, name='parens 2d'),
    L((1, 2), 3, '+-*/', name='3-digit'),
    L((4, 4), 2, '+-*/', 0.5, name='5 terms 2d'),
    L((3, 4), 3, '+-*/', 0.5, name='4-5 terms 3d'),
    L((5, 5), 3, '+-*/', 0.6, (0, 2), name='6 terms 3d'),
    L((6, 6), 3, '+-*/', 0.7, (0, 2), name='7 terms 3d (final)'),
]


LEVELS_V5 = LEVELS

_ENUM = {}


def enum_problems(name):
    """enumerated bridge levels (change 3 of the next-run brief): every problem of the level, in a fixed order."""
    if name in _ENUM:
        return _ENUM[name]
    two, one = range(10, 100), range(1, 10)
    if name == 'b1':    # copy a two-digit number
        ts = list(two)
    elif name == 'b2':  # two-digit identity: x+0, 0+x, x-0
        ts = [t for x in two for t in (('+', x, 0), ('+', 0, x), ('-', x, 0))]
    elif name == 'b3':  # tens plus units: 10k+d, d+10k
        ts = [t for k in one for d in one for t in (('+', 10 * k, d), ('+', d, 10 * k))]
    elif name in ('b4', 'b5'):  # two-digit +- one-digit, without (b4) / with (b5) a carry or borrow, result 0..99
        want = name == 'b5'
        ts = []
        for a in two:
            for d in one:
                if has_carry(a, d) == want and a + d <= 99:
                    ts += [('+', a, d), ('+', d, a)]
                if has_borrow(a, d) == want:
                    ts.append(('-', a, d))
    elif name == 'b6':  # two-digit +- two-digit, no carry or borrow, result 0..99
        ts = []
        for a in two:
            for c in two:
                if not has_carry(a, c) and a + c <= 99:
                    ts.append(('+', a, c))
                if a >= c and not has_borrow(a, c):
                    ts.append(('-', a, c))
    else:
        raise KeyError(name)
    _ENUM[name] = [problem_of(t) for t in ts]
    return _ENUM[name]


def _bridge_levels(add_first=False):
    E = lambda key, name, d=2: dict(ops=(1, 1), digits=d, opset='+-', nested=0.0, depth=None, name=name,
                                    bound=10 ** 6, enum=key)
    bridge = [E('b1', 'B1 copy 2-digit'), E('b2', 'B2 2-digit identity'), E('b3', 'B3 tens plus units'),
              E('b4', 'B4 2d+-1d no carry'), E('b5', 'B5 2d+-1d carry/borrow'), E('b6', 'B6 2d+-2d no carry')]
    bridge[0]['ops'] = (0, 0)
    # later levels: at least one operand with the full digit count (the v5 list keeps its inflated mix)
    rest = [dict(lv, full=True) if lv['digits'] >= 2 else dict(lv) for lv in LEVELS_V5[7:]]
    one = [dict(lv) for lv in LEVELS_V5[:7]]
    if add_first:  # one-digit + and -, the bridge, two-digit + and -, and only then multiplication
        return one[:5] + bridge + rest[:2] + one[5:] + rest[2:]
    return one + bridge + rest


LEVELS_BRIDGE = _bridge_levels()
# Two-digit addition does not depend on multiplication, which was run 1's slowest level. These orders put the
# bridge and the two-digit + and - levels ahead of it (proposed 2026-12-07; the owner's call).
LEVELS_BRIDGE_ADD = _bridge_levels(add_first=True)
LEVELS_V5_ADD = LEVELS_V5[:5] + LEVELS_V5[7:9] + LEVELS_V5[5:7] + LEVELS_V5[9:]


def level_list(name):
    return {'v5': LEVELS_V5, 'bridge': LEVELS_BRIDGE, 'bridge_add': LEVELS_BRIDGE_ADD, 'v5_add': LEVELS_V5_ADD}[name]


def enumerate_level(spec, max_n=5000):
    """all distinct problems of a level if there are at most max_n of them (tracked per problem), else None.
    Covers enumerated bridge levels and flat 0/1-operation levels over + - *."""
    if spec.get('enum'):
        ps = enum_problems(spec['enum'])
        return list(ps) if len(ps) <= max_n else None
    lo, hi = spec['ops']
    if hi > 1 or spec.get('deep') or spec.get('nested') or '/' in spec['opset'] or spec.get('depth'):
        return None
    d = spec['digits']
    nums = list(range(10 ** (d - 1) if spec.get('exact') and d > 1 else 0, 10 ** d))
    if hi == 1 and len(nums) ** 2 * len(spec['opset']) > 40 * max_n:
        return None
    ts = list(nums) if lo == 0 else []
    if hi == 1:
        ts += [(op, a, c) for op in spec['opset'] for a in nums for c in nums]
    bound = spec.get('bound', 10 ** 6)
    out = []
    for t in ts:
        if max_abs_intermediate(t) > bound:
            continue
        if spec.get('full') and max(len(str(abs(x))) for x in leaves(t)) < d:
            continue
        out.append(problem_of(t))
        if len(out) > max_n:
            return None
    return out


def ans_len(v):
    """answer length in tokens, sign included."""
    return len(str(abs(v))) + (1 if v < 0 else 0)


def bucket_key(p):
    """stratum of a problem: answer length, carry/borrow (single + or - only, else 2), sign, operand digits."""
    t = p['tree']
    ls = leaves(t)
    cb = 2
    if not isinstance(t, int) and isinstance(t[1], int) and isinstance(t[2], int) and t[0] in '+-' \
            and t[1] >= 0 and t[2] >= 0:
        cb = int(has_carry(t[1], t[2]) if t[0] == '+' else has_borrow(t[1], t[2]))
    dg = [len(str(abs(x))) for x in ls]
    pat = tuple(dg) if len(dg) <= 2 else (len(dg), max(dg))
    return (ans_len(p['value']), cb, int(p['value'] < 0), pat)


def eval_grid():
    """generalization grid. in-distribution: ops<=6, digits<=3, depth<=2."""
    g = []
    for k in [1, 2, 3, 4, 6]:
        g.append((f'ops{k}', 'ops', k, True, dict(ops=(k, k), digits=3, opset='+-*/', nested=0.5, depth=(0, 2))))
    for k in [8, 10, 12, 16]:
        g.append((f'ops{k}', 'ops', k, False, dict(ops=(k, k), digits=3, opset='+-*/', nested=0.5, depth=(0, 2), bound=10 ** 9)))
    for d in [1, 2, 3]:
        g.append((f'dig{d}', 'digits', d, True, dict(ops=(2, 2), digits=d, opset='+-*/', nested=0.3, exact=True)))
    for d in [4, 5, 6]:
        g.append((f'dig{d}', 'digits', d, False, dict(ops=(2, 2), digits=d, opset='+-*/', nested=0.3, exact=True, bound=10 ** 19)))
    for dp in [1, 2]:
        g.append((f'depth{dp}', 'depth', dp, True, dict(ops=(0, 0), digits=2, opset='+-*', deep=True, depth=(dp, dp), bound=10 ** 8)))
    for dp in [3, 4]:
        g.append((f'depth{dp}', 'depth', dp, False, dict(ops=(0, 0), digits=2, opset='+-*', deep=True, depth=(dp, dp), bound=10 ** 12)))
    for op in '+-*/':
        g.append((f'only{op}', 'opkind', op, True, dict(ops=(3, 3), digits=2, opset=op if op != '/' else '*/', nested=0.0)))
    g.append(('mixed_ood', 'mixed', 0, False, dict(ops=(8, 10), digits=4, opset='+-*/', nested=0.6, depth=(0, 3), bound=10 ** 12)))
    return g


# ---------------------------------------------------------------- parsing & probes

def parse_answer(ids, strict=False):
    """ids = generated token ids (after prompt). returns (scratch_ids, answer_int|None, ended).
    strict (owner decision, 2026-12-07): only the canonical digits count. A padded answer such as 3,0 (which
    reads as 03) or a negative zero is returned as its written text, e.g. '03', so it never equals the value."""
    try:
        k = ids.index(ETHINK)
    except ValueError:
        return ids, None, False
    scratch = ids[:k]
    rest = ids[k + 1:]
    neg = False
    digits = []
    ended = False
    for j, t in enumerate(rest):
        if j == 0 and t == NEG:
            neg = True
            continue
        if is_digit_id(t):
            digits.append(str(t - DIGIT0))
        elif t == EOS:
            ended = True
            break
        else:
            break
    if not digits or not ended:
        return scratch, None, ended
    v = int(''.join(digits)[::-1])
    if strict and ((len(digits) > 1 and digits[-1] == '0') or (neg and v == 0)):
        return scratch, ('-' if neg else '') + ''.join(digits)[::-1], ended
    return scratch, (-v if neg else v), ended


def numbers_in(ids):
    """all integers appearing in a token sequence (LSB-first runs, '~' sign)."""
    out, cur, neg = [], [], False
    for t in list(ids) + [PAD]:
        if is_digit_id(t):
            cur.append(str(t - DIGIT0))
        else:
            if cur:
                v = int(''.join(cur)[::-1])
                out.append(-v if neg else v)
                cur = []
            neg = (t == NEG)
    return out


def probe_score(scratch_ids, inter_vals):
    """fraction of a problem's non-final intermediate values that appear in its scratch."""
    targets = set(inter_vals[:-1])
    if not targets:
        return None
    nums = set(numbers_in(scratch_ids))
    return len(targets & nums) / len(targets)


def self_test(n=20000, seed=0):
    rng = random.Random(seed)
    assert human(num_str(1203)) == '1203' and human(num_str(-45)) == '-45'
    for spec in LEVELS + LEVELS_BRIDGE_ADD + [x[4] for x in eval_grid()]:
        for _ in range(max(1, n // 60)):
            p = make_problem(rng, spec)
            assert p is not None, spec
            t2 = parse(p['expr'])
            assert evaluate(t2) == p['value'], (p['expr'], evaluate(t2), p['value'])
            ans = encode(num_str(p['value'])) + [EOS]
            _, a, ended = parse_answer([ETHINK] + ans, strict=True)
            assert a == p['value'] and ended
    return True


if __name__ == '__main__':
    self_test()
    rng = random.Random(1)
    for i, lv in enumerate(LEVELS):
        p = make_problem(rng, lv)
        print(i, lv['name'], '|', human(p['expr']), '=', p['value'], '| lsb:', p['expr'])
    for name, axis, val, ind, spec in eval_grid():
        p = make_problem(rng, spec)
        print(name, ind, human(p['expr'])[:100], '=', p['value'])
    print('self-test ok, vocab', V)
