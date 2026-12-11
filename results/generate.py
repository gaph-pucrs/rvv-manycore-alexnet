"""Builds the tables and figures of the AlexNet experiments from the runs' logs.

Inputs:
  Memphis-V/sim/testcase_4x4_alexnet_<cfg>/alexnet_<cfg>_scenario/
                                the 4x4 runs (make run-<cfg> in Memphis-V/sim), cfg = scalar, v64, v128,
                                v256: the PEs' logs (log/log<X>x<Y>.txt, the tables debug.h prints), the
                                scenario YAML (mapping) and, for v256, debug/scheduling_report.txt
  results/single_core/<cfg>.log the single-core runs (RS5/app/alexnet, make run-alexnet in RS5/sim):
                                their per-layer cycles
  results/manual_mapping.yaml   the manual mapping, for Table 4
  Memphis-V/applications/alexnet/cnn_std.h
                                the layer shapes, for Tables 2 and 3

Outputs, in results/: tab/table<N>.tex and fig/figure<N>.tex, as LaTeX,
and csv/<name>.csv with the numbers of each.

    python results/generate.py [--runs <dir with the runs>]

Run from anywhere with a python that has pandas, numpy and pyyaml.
"""

import argparse
import glob
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml


OUT  = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(OUT)
SIM  = os.path.join(REPO, "Memphis-V", "sim")
CFGS = ["scalar", "v64", "v128", "v256"]

NAMES  = {"scalar": "Scalar", "v64": "VLEN 64", "v128": "VLEN 128", "v256": "VLEN 256"}
LAYERS = ["Conv 1", "Conv 2", "Conv 3", "Conv 4", "Conv 5", "FCs"]

# core area relative to the scalar core (Nunes et al., ISCAS), for Table 6
AREA = {"scalar": 1.00, "v64": 2.87, "v128": 4.44, "v256": 7.85}

# the single-core steps of each layer: conv with its relu and maxpool; the three fc layers together
SINGLE_PARTS = [["conv1", "relu1", "pool1"], ["conv2", "relu2", "pool2"], ["conv3", "relu3"],
                ["conv4", "relu4"], ["conv5", "relu5", "pool5"],
                ["fc6", "relu6", "fc7", "relu7", "fc8"]]


# ---------------------------------------------------------------------------------------------
# Inputs

# $$$_<pe>_<app>_<task id>_<kind>,<fields> (applications/alexnet/debug.h)
LINE = re.compile(r"\$\$\$_(\d+x\d+)_\d+_(\d+)_(hdr|row|row-overflow),(.*)")
INTS = ["id", "inf", "bytes", "to", "tf", "cycles", "mul", "vmac", "value"]


def read_rows(scenario):
    """One row per measurement of every task of the run (see debug.h)"""
    header, lines = None, []
    for path in sorted(glob.glob(os.path.join(scenario, "log", "log*.txt"))):
        for line in open(path, errors="replace"):
            m = LINE.match(line.rstrip("\n"))
            if not m:
                continue
            pe, task_id, kind, fields = m.groups()
            if kind == "hdr":
                header = ["pe", "id"] + fields.split(",")
            elif kind == "row":
                lines.append([pe, task_id] + fields.split(","))
            else:
                sys.exit(f"{scenario}: {fields}: rows dropped")
    if header is None:
        sys.exit(f"{scenario}: no table in the logs")

    rows = pd.DataFrame(lines, columns=header)
    for column in INTS + ["peer"]:
        rows[column] = pd.to_numeric(rows[column]).astype("Int64")
    names = rows.groupby("id").task.first()
    rows["peer"] = rows.peer.map(names)
    return rows


def app_start(scenario):
    """The tick the app started at: the mapper's "App 1 started" """
    for path in sorted(glob.glob(os.path.join(scenario, "log", "log*.txt"))):
        for line in open(path, errors="replace"):
            if m := re.search(r"App 1 started at (-?\d+)", line):
                return int(m.group(1)) % 2**32   # printed as a signed 32-bit int
    sys.exit(f"{scenario}: no \"App 1 started\" in the logs")


def run_mapping(scenario):
    """task -> (X, Y), from the run's scenario YAML"""
    path, = glob.glob(os.path.join(scenario, "*.yaml"))
    mapping = yaml.safe_load(open(path))["apps"][0]["static_mapping"]
    return {task: tuple(pe) for task, pe in mapping.items()}


class Run:
    """A 4x4 run: its rows, start tick, end tick (its last row) and mapping"""
    def __init__(self, runs, cfg):
        self.dir     = os.path.join(runs, f"testcase_4x4_alexnet_{cfg}", f"alexnet_{cfg}_scenario")
        self.rows    = read_rows(self.dir)
        self.start   = app_start(self.dir)
        self.end     = self.rows.tf.max()
        self.total   = self.end - self.start
        self.mapping = run_mapping(self.dir)

    def tasks(self, pattern):
        return self.rows[self.rows.task.str.fullmatch(pattern)]


def single_core():
    """cfg -> {step: cycles}, from the RS5 logs' PIPELINE STATS, plus total: the whole inference
    (total_cycles, which also counts the code between the steps)"""
    out = {}
    for cfg in CFGS:
        text  = open(os.path.join(OUT, "single_core", f"{cfg}.log")).read()
        stats = text.split("task,cycles,mul,vmac\n")[1].split("---")[0]
        out[cfg] = {line.split(",")[0]: int(line.split(",")[1]) for line in stats.split()}
        out[cfg]["total"] = int(re.search(r"total_cycles: (\d+)", text).group(1))
    return out


def single_layers(single):
    """cfg -> cycles of each of LAYERS (SINGLE_PARTS), then the total"""
    return {cfg: [sum(single[cfg][step] for step in parts) for parts in SINGLE_PARTS] + [single[cfg]["total"]]
            for cfg in CFGS}


def shapes():
    """The #defines of cnn_std.h"""
    path = os.path.join(REPO, "Memphis-V", "applications", "alexnet", "cnn_std.h")
    out  = {}
    for name, value in re.findall(r"#define (\w+)\s+(\S.*)", open(path).read()):
        try:
            out[name] = int(eval(re.sub(r"[A-Z]\w+", lambda m: str(out[m.group(0)]), value)))
        except (KeyError, SyntaxError, NameError):
            pass
    return out


def layer_table(s):
    """One row per conv and fc layer: input size, channels, kernel, output and multiplications"""
    out = []
    for L in range(1, 6):
        if L == 1:
            h, w, c = s["IMAGE_HEIGHT"], s["IMAGE_WIDTH"], s["IMAGE_CHANNELS"]
        elif f"POOL{L - 1}_HEIGHT" in s:
            h, w, c = s[f"POOL{L - 1}_HEIGHT"], s[f"POOL{L - 1}_WIDTH"], s[f"CONV{L - 1}_CHANNELS"]
        else:
            h, w, c = s[f"CONV{L - 1}_HEIGHT"], s[f"CONV{L - 1}_WIDTH"], s[f"CONV{L - 1}_CHANNELS"]
        k, co = s[f"CONV{L}_KERNEL"], s[f"CONV{L}_CHANNELS"]
        ho, wo = s[f"CONV{L}_HEIGHT"], s[f"CONV{L}_WIDTH"]
        out.append(dict(layer=L, kind="conv", stride=s[f"CONV{L}_STRIDE"], pad=s[f"CONV{L}_PAD"],
                        in_h=h, in_w=w, in_c=c, k=k, out_h=ho, out_w=wo, out_c=co,
                        mul=ho * wo * co * k * k * c,
                        pool=(s[f"POOL{L}_HEIGHT"], s[f"POOL{L}_WIDTH"]) if f"POOL{L}_HEIGHT" in s else None))
    fc_in = s["FC6_IN"]
    for L in (6, 7, 8):
        fc_out = s[f"FC{L}_OUT"]
        out.append(dict(layer=L, kind="fc", in_c=fc_in, out_c=fc_out, mul=fc_in * fc_out))
        fc_in = fc_out
    return out


# ---------------------------------------------------------------------------------------------
# NoC traffic

def route(a, b):
    """XY routing: the links (source router, next router) from a to b"""
    (x, y), (tx, ty) = a, b
    while x != tx:
        d = 1 if tx > x else -1
        yield (x, y), (x + d, y)
        x += d
    while y != ty:
        d = 1 if ty > y else -1
        yield (x, y), (x, y + d)
        y += d


def pair_sends(run):
    """(sender, receiver) -> (bytes, packets): one message delivery is one packet"""
    sends = run.rows[run.rows.kind == "send"]
    return sends.groupby(["task", "peer"]).agg(bytes=("bytes", "sum"), packets=("bytes", "size"))


def traffic(pairs, mapping, which):
    """Bytes x hops and the bytes on the busiest link of the pairs which(sender, receiver) selects"""
    hops, links = 0, {}
    for (a, b), r in pairs.iterrows():
        if not which(a, b):
            continue
        for link in route(mapping[a], mapping[b]):
            hops += r.bytes
            links[link] = links.get(link, 0) + r.bytes
    return hops, max(links.values())


# ---------------------------------------------------------------------------------------------
# Scheduler states (Figure 7)

class Intervals:
    """Sorted, disjoint intervals [starts, ends), with the time they cover up to any tick"""
    def __init__(self, starts, ends):
        order        = np.argsort(starts, kind="stable")
        self.starts  = np.asarray(starts, dtype=np.int64)[order]
        self.lengths = np.asarray(ends, dtype=np.int64)[order] - self.starts
        self.covered = np.concatenate([[0], np.cumsum(self.lengths)])

    def until(self, t):
        t = np.asarray(t, dtype=np.int64)
        if len(self.starts) == 0:
            return np.zeros(t.shape, dtype=np.int64)
        i  = np.searchsorted(self.starts, t, side="right") - 1
        ic = np.clip(i, 0, len(self.starts) - 1)
        partial = np.clip(t - self.starts[ic], 0, self.lengths[ic])
        return np.where(i >= 0, self.covered[ic] + partial, 0)

    def within(self, rows):
        """The time covered inside the rows' [to, tf)"""
        return int((self.until(rows.tf.to_numpy("int64")) - self.until(rows.to.to_numpy("int64"))).sum())


def intersect(a0, a1, b0, b1):
    """The intersection of two lists of sorted, disjoint intervals"""
    i = j = 0
    o0, o1 = [], []
    while i < len(a0) and j < len(b0):
        lo, hi = max(a0[i], b0[j]), min(a1[i], b1[j])
        if lo < hi:
            o0.append(lo)
            o1.append(hi)
        if a1[i] < b1[j]:
            i += 1
        else:
            j += 1
    return o0, o1


# scheduling_report.txt: <PE address X*256+Y> <event> <tick>; the event is the id of the task the
# scheduler gives the core to (app 1: 256 + its index), or one of (MAestro/src/task_scheduler.c)
INTERRUPTION, SCHEDULER, IDLE = 0x10000, 0x40000, 0x80000


def scheduler_states(run):
    """Per task, from the app's start to the task's last row, the cycles it spends in each state.

    From the scheduling report, the core of each PE runs, from each event to the next: a task
    (from the scheduler giving it the core), the kernel (an interruption or the scheduler) or nothing
    (idle). With the task's rows:
      comp:  the task runs, inside one of its compute rows
      brecv: inside one of its recv rows, but neither the task nor kernel work that ends in giving
             the core to a task runs (the kernel's interruptions while the core idles count)
      bsend: the same, inside one of its send rows
      ready: from its first row, outside its recv and send rows, another task of its PE runs inside
             one of that task's compute rows
      other: the rest: the kernel (system calls, interruptions, scheduling), the task running outside
             its compute rows, and the time before its first row
    """
    report = pd.read_csv(os.path.join(run.dir, "debug", "scheduling_report.txt"), sep="\t",
                         header=None, names=["pe", "event", "tick"])
    rows  = run.rows
    ids   = rows.groupby("task").id.first() + 256
    pe_of = {task: run.mapping[task][0] * 256 + run.mapping[task][1] for task in ids.index}

    cores = {}
    for pe, events in report.groupby("pe"):
        event = events.event.to_numpy()[:-1]
        t0    = events.tick.to_numpy("int64")[:-1]
        t1    = events.tick.to_numpy("int64")[1:]
        # the event each kernel interval ends in: the next task or idle
        runs   = event < INTERRUPTION
        stops  = runs | (event == IDLE)
        nxt    = np.minimum.accumulate(np.where(stops, np.arange(len(event)), len(event))[::-1])[::-1]
        ends   = np.where(nxt < len(event), event[np.minimum(nxt, len(event) - 1)], IDLE)
        kernel = ((event == INTERRUPTION) | (event == SCHEDULER)) & (ends != IDLE)
        cores[pe] = (event, t0, t1, kernel)

    computing = {}   # task -> the intervals it runs inside its compute rows
    for task in ids.index:
        event, t0, t1, _ = cores[pe_of[task]]
        mine    = event == ids[task]
        compute = rows[(rows.task == task) & (rows.kind == "compute")].sort_values("to")
        computing[task] = intersect(t0[mine], t1[mine], compute.to.to_numpy("int64"), compute.tf.to_numpy("int64"))

    out = {}
    for task in ids.index:
        event, t0, t1, kernel = cores[pe_of[task]]
        mine   = event == ids[task]
        runs   = Intervals(t0[mine], t1[mine])
        busy   = Intervals(t0[mine | kernel], t1[mine | kernel])
        others = [u for u in ids.index if pe_of[u] == pe_of[task] and u != task]
        comp_o = Intervals(np.concatenate([computing[u][0] for u in others] + [[]]),
                           np.concatenate([computing[u][1] for u in others] + [[]]))

        t     = rows[rows.task == task]
        end   = int(t.tf.max())
        first = int(t.to.min())
        recv, send, compute = (t[t.kind == kind] for kind in ("recv", "send", "compute"))

        state = {"comp":  runs.within(compute),
                 "brecv": int((recv.tf - recv.to).sum()) - busy.within(recv),
                 "bsend": int((send.tf - send.to).sum()) - busy.within(send),
                 "ready": int(comp_o.until(end) - comp_o.until(first)) - comp_o.within(recv) - comp_o.within(send)}
        state["other"] = end - run.start - sum(state.values())
        out[task] = state
    return pd.DataFrame(out).T


# ---------------------------------------------------------------------------------------------
# Tables

def mega(v, digits=1):
    return f"{v / 1e6:.{digits}f}"


def table2(s):
    layers = layer_table(s)
    total  = sum(l["mul"] for l in layers)
    lines  = []
    for l in layers:
        L = l["layer"]
        if l["kind"] == "conv":
            lines.append(f"    {L} & CONV ($S{{=}}{l['stride']}$, $P{{=}}{l['pad']}$) & {l['in_h']}x{l['in_w']}x{l['in_c']} & "
                         f"{l['k']}x{l['k']}x{l['in_c']} (x{l['out_c']}) & {l['out_h']}x{l['out_w']}x{l['out_c']} & {l['mul']:,} \\\\ \\hline")
            if l["pool"]:
                ph, pw = l["pool"]
                lines.append(f"    {L} & MAX-POOL ($S{{=}}2$) & {l['out_h']}x{l['out_w']}x{l['out_c']} & 3x3 & {ph}x{pw}x{l['out_c']} & \\\\ \\hline")
        else:
            src = f"{s['POOL5_HEIGHT']}x{s['POOL5_WIDTH']}x{s['CONV5_CHANNELS']}" if L == 6 else f"{l['in_c']}"
            lines.append(f"    {L} & FC & {src} & {l['in_c']}x{l['out_c']} & {l['out_c']} & {l['mul']:,} \\\\ \\hline" + (" \\hline" if L == 8 else ""))
    tex = TABLE2_HEAD + "\n".join(lines) + "\n" + TABLE2_TAIL.replace("@TOTAL@", f"{total:,}")
    csv = pd.DataFrame(layers).drop(columns=["pool"])
    return csv, tex


def table3(s, run):
    layers = layer_table(s)
    rec = []
    for l in layers:
        L = l["layer"]
        if l["kind"] == "conv":
            tasks = run.tasks(rf"c{L}_\d+").task.nunique()
            rec.append(dict(layer=f"Conv~{L}", inputs=l["in_c"], strategy="Single" if tasks == l["in_c"] else "Multi",
                            mul=l["mul"], tasks=tasks, per_task=l["in_c"] // tasks, mul_task=l["mul"] // tasks))
        else:
            tasks = run.tasks(rf"f{L}_\d+").task.nunique()
            rec.append(dict(layer=f"FC~{L}", inputs=l["in_c"], strategy="Output neuron", mul=l["mul"], tasks=tasks,
                            per_task="all", mul_task=l["mul"] // tasks, outputs=l["out_c"] // tasks))
    t = pd.DataFrame(rec)
    lines = []
    for r in t.itertuples():
        lines.append(f"    {r.layer} & {r.inputs:,} & {r.strategy} & {r.mul:,} & {r.tasks} & {r.per_task} & {r.mul_task:,} \\\\")
        if r.layer == "Conv~5":
            lines.append("    \\hline")
    fc = t[t.strategy == "Output neuron"].outputs.astype(int).tolist()
    tex = (TABLE3_HEAD.replace("@FC6@", str(fc[0])).replace("@FC7@", str(fc[1])).replace("@FC8@", str(fc[2]))
           + "\n".join(lines) + "\n" + TABLE3_TAIL)
    return t, tex


def table4(run, manual):
    pairs = pair_sends(run)
    conv  = lambda a, b: a[0] in "cj" and b[0] in "cj"
    fc    = lambda a, b: a[0] == "f" and b[0] == "f"
    rec = []
    for name, which, scale, unit, digits in [("Conv. traffic $\\times$ hops (MB)", conv, 1e6, 0, 2),
                                             ("Busiest conv. link (MB)", conv, 1e6, 1, 2),
                                             ("FC traffic $\\times$ hops (MB)", fc, 1e6, 0, 3),
                                             ("Busiest FC link (KB)", fc, 1e3, 1, 1)]:
        m = round(traffic(pairs, manual, which)[unit] / scale, digits)
        a = round(traffic(pairs, run.mapping, which)[unit] / scale, digits)
        # the reduction of the values shown, so that the table can be checked by hand
        rec.append(dict(metric=name, manual=m, aware=a, reduction=100 * (1 - a / m), digits=digits))
    t = pd.DataFrame(rec)
    lines = [f"    {r.metric} & {r.manual:.{r.digits}f} & {r.aware:.{r.digits}f} & {r.reduction:.1f}\\% \\\\" for r in t.itertuples()]
    return t.drop(columns="digits"), TABLE4_HEAD + "\n".join(lines) + "\n" + TABLE4_TAIL


def table5(layers):
    names = ["Conv~1", "Conv~2", "Conv~3", "Conv~4", "Conv~5", "FC~6--8"]
    rec, lines = [], []
    for i, name in enumerate(names + ["Total"]):
        v = {c: round(layers[c][i] / 1e6, 1) for c in CFGS}
        # the speedups of the values shown, so that the table can be checked by hand
        rec.append(dict(layer=name, **v, **{c + "_speedup": v["scalar"] / v[c] for c in CFGS[1:]}))
        cells = [f"{v['scalar']:.1f}"] + [f"{v[c]:.1f} ({v['scalar'] / v[c]:.2f}$\\times$)" for c in CFGS[1:]]
        if name == "Total":
            lines.append("    \\hline")
            cells = [f"\\textbf{{{x}}}" for x in cells]
            name = "\\textbf{Total}"
        lines.append(f"    {name} & " + " & ".join(cells) + " \\\\")
    return pd.DataFrame(rec), TABLE5_HEAD + "\n".join(lines) + "\n" + TABLE5_TAIL


def table6(layers, runs):
    rec, lines = [], []
    for c in CFGS:
        single = layers[c][-1]
        many   = runs[c].total
        s_single, s_many, s_comb = layers["scalar"][-1] / single, single / many, layers["scalar"][-1] / many
        r = dict(pe=NAMES[c], single=single / 1e6, many=many / 1e6, speedup_single=s_single, speedup_many=s_many,
                 speedup_combined=s_comb, area=AREA[c], pollack_single=s_single / math.sqrt(AREA[c]),
                 pollack_many=s_comb / math.sqrt(16 * AREA[c]))
        rec.append(r)
        lines.append(f"    {r['pe']} & {mega(single)} & {mega(many)} & {s_single:.2f}$\\times$ & {s_many:.2f}$\\times$ & "
                     f"{s_comb:.2f}$\\times$ & {AREA[c]:.2f}$\\times$ & {r['pollack_single']:.2f} & {r['pollack_many']:.2f} \\\\")
    return pd.DataFrame(rec), TABLE6_HEAD + "\n".join(lines) + "\n" + TABLE6_TAIL


# ---------------------------------------------------------------------------------------------
# Figures

def task_label(task):
    """Figure label of a task: (L<n>)\\PSs[i], (L<n>)\\PSm[i], (L<n>)Acc, FC_<n>[i]"""
    if task[0] == "f":
        L, i = re.match(r"f(\d)_(\d+)", task).groups()
        return f"$FC_{L}[{i}]$"
    L = int(task[1])
    if task[0] == "j":
        return f"$(L{L})Acc$"
    return f"$(L{L})\\PS{'s' if L == 1 else 'm'}[{task.split('_')[1]}]$"


def figure3(run):
    """Mapping: up to three boxes per PE, conv tasks, then the join, then the fc task"""
    pos = run.mapping
    rec, lines = [], []
    for Y in [3, 2, 1, 0]:
        lines.append(f"% Row Y = {Y}")
        for X in range(4):
            tasks = sorted((t for t, p in pos.items() if p == (X, Y)), key=lambda t: (t[0] == "f", t[0] == "j", t))
            boxes = [("mapMgr", "Mapper", "Management task")] if (X, Y) == (0, 0) else []
            for t in tasks:
                rec.append(dict(task=t, x=X, y=Y))
                if t[0] == "f":
                    boxes.append((f"mapF{t[1]}", task_label(t), "FC worker, gather" if t == "f8_0" else "FC worker"))
                elif t[0] == "j":
                    boxes.append((f"mapL{t[1]}a", task_label(t), "Accumulator"))
                else:
                    boxes.append((f"mapL{t[1]}w", task_label(t), "Worker"))
            free  = list(range(len(boxes), 3))
            boxes += [("mapFree", "", "")] * len(free)
            lines.append(f"\\mapTile{{{X}}}{{{Y}}}" + "".join(f"{{{c}}}{{{t}}}{{{s}}}" for c, t, s in boxes))
            for k in free:
                lines.append(f"\\node[font=\\sffamily\\bfseries\\tiny, text=black!40] at (87.6+273.65*{X}+7.9+125.25,"
                             f"26.0+242.25*{3 - Y}+{22 + 69.9 * k:.1f}+34.25) {{(vacant)}};")
    return pd.DataFrame(rec), FIGURE3_HEAD + "\n".join(lines) + "\n" + FIGURE3_TAIL


def figure4(run):
    """Packets per link of Conv 1 and Conv 2: c1_* -> j1, j1 -> c2_*, c2_* -> j2"""
    pairs = pair_sends(run)
    pos   = run.mapping
    c1    = sorted(t for t in pos if re.fullmatch(r"c1_\d+", t))
    c2    = sorted(t for t in pos if re.fullmatch(r"c2_\d+", t))
    panels = [(c1, ["j1"]), (["j1"], c2), (c2, ["j2"])]

    rec, lines = [], []
    for p, (src, dst) in enumerate(panels):
        links, local = {}, []
        for a in src:
            for b in dst:
                n = int(pairs.packets[(a, b)])
                rec.append(dict(panel="abc"[p], sender=a, receiver=b, packets=n))
                if pos[a] == pos[b]:
                    local.append(f"{a}->{b}")
                for link in route(pos[a], pos[b]):
                    links[link] = links.get(link, 0) + n
        lines.append(f"% ({'abc'[p]}) " + ", ".join(src) + " -> " + ", ".join(dst)
                     + ("; on the same PE, no link: " + ", ".join(local) if local else ""))
        on = {}
        for t in src + dst:
            on.setdefault(pos[t], []).append(t)
        for (x, y), ts in on.items():
            if len(ts) == 1:
                lines.append(f"\\nocTask{{{p}}}{{{x}}}{{{y}}}{{{noc_color(ts[0])}}}{{{noc_label(ts[0], True)}}}")
            else:
                a, b = ts
                lines.append(f"\\nocTaskTwo{{{p}}}{{{x}}}{{{y}}}{{{noc_color(a)}}}{{{noc_label(a, False)}}}"
                             f"{{{noc_color(b)}}}{{{noc_label(b, False)}}}")
        top = max(links.values())
        for ((x, y), (tx, ty)), n in sorted(links.items(), key=lambda kv: (kv[0][0][1], kv[0][0][0], direction(*kv[0]))):
            lines.append(f"\\flow{direction((x, y), (tx, ty))}{{{p}}}{{{x}}}{{{y}}}{{{n}}}{{{0.6 + 0.9 * n / top:.2f}}}"
                         f"   % {x}x{y} -> {tx}x{ty}")
        lines.append("%")
    return pd.DataFrame(rec), FIGURE4_HEAD + "\n".join(lines) + "\n" + FIGURE4_TAIL


def direction(a, b):
    (x, y), (tx, ty) = a, b
    return "E" if tx > x else "W" if tx < x else "N" if ty > y else "S"


def noc_color(task):
    return f"nocL{task[1]}{'a' if task[0] == 'j' else 'w'}"


def noc_label(task, two_lines):
    """Alone on its PE, the label takes two lines: $(L<n>)$\\\\$\\PSs[i]$"""
    label = task_label(task)
    if not two_lines:
        return label
    m = re.match(r"\$\((L\d)\)(.*)\$", label)
    return f"$({m.group(1)})$\\\\${m.group(2)}$"


def accumulated_axis(values, speedups, conv1_ys, cfgs, labels):
    """The plots and labels of one panel of Figure 5"""
    lines = []
    for c in CFGS:
        lines.append(f"% {NAMES[c]}")
        lines.append(f"\\addplot[{STYLE[c]}]")
        lines.append("coordinates {" + " ".join(f"({l},{v:.3f})" for l, v in zip(LAYERS, values[c])) + "};")
    lines.append("\\legend{" + ", ".join(NAMES[c] for c in CFGS) + "}")
    lines += labels(values, speedups)
    lines.append("% Conv 1: stacked to the left of the points, top to bottom")
    for c, y in zip(cfgs, conv1_ys):
        lines.append(f"\\node[{LABEL[c]}, anchor=east] at ([xshift=-4pt]axis cs:Conv 1,{y:.3f}) {{{speedups[c][0]:.2f}$\\times$}};")
    return lines


STYLE = {"scalar": "black, thick, mark=square*, mark size=1.8pt",
         "v64": "green!50!black, thick, dashdotted, mark=diamond*, mark size=2.4pt, mark options={solid}",
         "v128": "blue, thick, dashed, mark=triangle*, mark size=2.2pt, mark options={solid}",
         "v256": "red, thick, densely dotted, mark=*, mark size=1.8pt, mark options={solid}"}
LABEL = {"scalar": "lblS", "v64": "lblC", "v128": "lblA", "v256": "lblB"}


def figure5(layers, runs):
    """(a) single core: accumulated layer cycles; (b) manycore: the cycle each layer completes at
    (Conv L: the last compute row of jL; FCs: the run's last row)"""
    vector = CFGS[1:]

    # the points are x10^9 cycles to 4 decimals, as in the csv; (a)'s labels come from the cycles,
    # (b)'s from the points
    single = {c: np.cumsum(layers[c][:-1]) for c in CFGS}
    s_val  = {c: np.round(single[c] / 1e9, 4) for c in CFGS}
    s_spd  = {c: single["scalar"] / single[c] for c in CFGS}

    many = {}
    for c in CFGS:
        r       = runs[c]
        compute = r.rows[r.rows.kind == "compute"]
        ends    = [compute[compute.task == f"j{L}"].tf.max() for L in range(1, 6)] + [r.end]
        many[c] = np.array([e - r.start for e in ends], dtype=float)
    m_val = {c: np.round(many[c] / 1e9, 4) for c in CFGS}
    m_spd = {c: m_val["scalar"] / m_val[c] for c in CFGS}

    # (a) labels: VLEN 64 and 128 above-left of their points, VLEN 256 below-right, except at Conv 5
    # (straight below) and FCs (below-left, inside the axis); Conv 1's stacked 0.06 x ymax apart
    def labels_a(values, speedups):
        out = ["% Speedup over the scalar baseline"]
        for c in vector:
            for l, v, s in list(zip(LAYERS, values[c], speedups[c]))[1:]:
                a = {"FCs": "north east, yshift=-3pt", "Conv 5": "north, yshift=-2pt"}.get(l, "north west") if c == "v256" else "south east"
                out.append(f"\\node[{LABEL[c]}, anchor={a}] at (axis cs:{l},{v:.3f}) {{{s:.2f}$\\times$}};")
        return out
    order_a = sorted(vector, key=lambda c: -s_val[c][0])
    step_a  = 12 * 0.06
    top_a   = max(max(s_val[c][0] for c in vector), (len(vector) - 0.5) * step_a)
    panel_a = accumulated_axis(s_val, s_spd, [top_a - i * step_a for i in range(len(vector))], order_a, labels_a)

    # (b) labels: VLEN 64 straight above (FCs: above-left), VLEN 128 above-left, VLEN 256 below-left;
    # Conv 1's 0.075 x ymax apart, centred on the mean of their points
    def labels_b(values, speedups):
        out = ["% Labels: speedup over the scalar manycore"]
        for c in vector:
            for l, v, s in list(zip(LAYERS, values[c], speedups[c]))[1:]:
                if c == "v64":
                    where = ("south east, yshift=6pt", "[xshift=2pt]") if l == "FCs" else ("south, yshift=3pt", "")
                else:
                    where = ("south east" if c == "v128" else "north east", "[xshift=-3pt]")
                at = f"({where[1]}axis cs:{l},{v:.3f})" if where[1] else f"(axis cs:{l},{v:.3f})"
                out.append(f"\\node[{LABEL[c]}, anchor={where[0]}] at {at} {{{s:.2f}$\\times$}};")
        return out
    order_b = sorted(vector, key=lambda c: -m_val[c][0])
    step_b  = 1.4 * 0.075
    mean_b  = np.mean([m_val[c][0] for c in vector])
    panel_b = accumulated_axis(m_val, m_spd, [mean_b + step_b * (1 - i) for i in range(len(vector))], order_b, labels_b)

    rec = []
    for c in CFGS:
        for i, l in enumerate(LAYERS):
            rec.append(dict(config=c, layer=l, single=s_val[c][i], single_speedup=s_spd[c][i],
                            many=m_val[c][i], many_speedup=m_spd[c][i]))
    tex = FIGURE5_HEAD + "\n".join(panel_a) + "\n" + FIGURE5_MIDDLE + "\n".join(panel_b) + "\n" + FIGURE5_TAIL
    return pd.DataFrame(rec), tex


def figure6(layers, runs):
    """Timeline: Conv L from the first compute row of its cL_* to the last of jL; FCs from the first
    compute row of the f6s to the run's last row. Every panel on the scalar run's scale."""
    scalar_single = layers["scalar"][-1]
    rec = []
    for c in CFGS:
        r = runs[c]
        compute = r.rows[r.rows.kind == "compute"]
        spans = [(compute[compute.task.str.fullmatch(rf"c{L}_\d+")].to.min(), compute[compute.task == f"j{L}"].tf.max())
                 for L in range(1, 6)]
        spans.append((compute[compute.task.str.fullmatch(r"f6_\d+")].to.min(), r.end))
        for l, (s, e) in zip(LAYERS, spans):
            rec.append(dict(config=c, layer=l, start=(s - r.start) / 1e6, end=(e - r.start) / 1e6,
                            total=r.total / 1e6, speedup=scalar_single / r.total))
    t     = pd.DataFrame(rec)
    step  = 200
    xmax  = math.ceil(round(t.end.max(), 1) / step) * step
    lines = []
    for c in CFGS:
        d = t[t.config == c].reset_index(drop=True)
        lines.append(f"\\nextgroupplot[title={{{NAMES[c]}: {d.total[0]:.0f}$\\times 10^6$ cycles, {d.speedup[0]:.2f}$\\times$ over the scalar single core}}, "
                     f"xmax={xmax}, xtick distance={step}"
                     + (r", xlabel={Clock cycles from the start of the inference ($\times 10^6$)}" if c == CFGS[-1] else "") + "]")
        for k, r in d.iterrows():
            lines.append(f"\\draw[fill=c{k}, draw=c{k}!70!black, line width=0.3pt] (axis cs:{r.start:.1f},{k + 1 - 0.3:.1f}) "
                         f"rectangle (axis cs:{r.end:.1f},{k + 1 + 0.3:.1f});")
    return t, FIGURE6_HEAD + "\n".join(lines) + "\n" + FIGURE6_TAIL


def figure7(run):
    """Average time per task of each group in each scheduler state (scheduler_states), VLEN 256"""
    groups = ([(rf"c{L}_\d+", f"$(L{L})\\PS{'s' if L == 1 else 'm'}$", L) for L in range(1, 6)]
              + [(f"j{L}", f"$(L{L})Acc$", L + 5.5) for L in range(1, 6)]
              + [(rf"f{L}_\d+", f"$FC_{L}$", L + 6) for L in (6, 7, 8)])
    states = scheduler_states(run) / 1e6
    rec = []
    for pattern, label, y in groups:
        mean = states[states.index.str.fullmatch(pattern)].mean()
        rec.append(dict(group=label, y=y, **mean.to_dict()))
    t = pd.DataFrame(rec).round(2)   # the csv's precision; the figure is drawn from it
    ys    = ",".join(f"{y:g}" for y in t.y)
    names = ",".join(t.group)
    total = (t.comp + t.ready + t.brecv + t.bsend + t.other).max()
    lines = []
    for state, color in [("comp", "s1"), ("ready", "s2"), ("brecv", "s4"), ("bsend", "s3"), ("other", "s5")]:
        lines.append(f"\\addplot[fill={color}] coordinates {{" + "".join(f"({v:.1f},{y:g}) " for v, y in zip(t[state], t.y)) + "};")
    head = (FIGURE7_HEAD.replace("@YTICKS@", ys).replace("@YLABELS@", names)
            .replace("@XMAX@", str(math.ceil(total / 10) * 10 + 10)))
    return t, head + "\n".join(lines) + "\n" + FIGURE7_TAIL


# ---------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", default=SIM, help="the dir with the testcase_4x4_alexnet_<cfg> runs (default: Memphis-V/sim)")
    args = parser.parse_args()

    runs   = {c: Run(args.runs, c) for c in CFGS}
    layers = single_layers(single_core())
    s      = shapes()
    manual = {t: tuple(p) for t, p in yaml.safe_load(open(os.path.join(OUT, "manual_mapping.yaml"))).items()}

    results = {"tab/table2":  table2(s),
               "tab/table3":  table3(s, runs["v128"]),
               "tab/table4":  table4(runs["v128"], manual),
               "tab/table5":  table5(layers),
               "tab/table6":  table6(layers, runs),
               "fig/figure3": figure3(runs["v128"]),
               "fig/figure4": figure4(runs["v128"]),
               "fig/figure5": figure5(layers, runs),
               "fig/figure6": figure6(layers, runs),
               "fig/figure7": figure7(runs["v256"])}

    for name, (csv, tex) in results.items():
        for path, write in [(os.path.join(OUT, name + ".tex"), lambda f: f.write(tex)),
                            (os.path.join(OUT, "csv", os.path.basename(name) + ".csv"), lambda f: csv.to_csv(f, index=False))]:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                write(f)
        print(f"wrote {os.path.join(OUT, name)}.tex", file=sys.stderr)


# ---------------------------------------------------------------------------------------------
# The fixed parts of the tables and figures

TABLE2_HEAD = r"""\begin{table*}[!t]
  \caption{AlexNet layer parameters (torchvision implementation \cite{torchvision}), and multiplications per layer. $S$ is the stride and $P$ the zero padding on each border.}
  \label{tab:alexnet_layers}
  \centering
\resizebox{0.9\textwidth}{!}{%

    \begin{tabular}{|C{1.5cm}|C{3.6cm}|C{3.4cm}|C{4cm}|C{3cm}|C{3cm}|}
        \hline
    \textbf{Layer} & \textbf{Operation} & \textbf{Input Size} & \textbf{Weight/ Filter Size} & \textbf{Output Size} & \textbf{Multiplications}\\ \hline \hline
"""

TABLE2_TAIL = r"""    \multicolumn{5}{|l|}{\textbf{Total number of multiplications:}}
    & \textbf{@TOTAL@} \\ \hline
    \end{tabular}
}
\end{table*}
"""

TABLE3_HEAD = r"""\begin{table*}[!t]
  \caption{Task partitioning for AlexNet. In the convolution layers, each $PS$ task receives a contiguous block of input channels. In the FC layers, each task receives all inputs and computes @FC6@ ($FC_6$), @FC7@ ($FC_7$), or @FC8@ ($FC_8$) output neurons.}
  \label{tab:task_division}
  \centering
  \small

    \begin{tabular}{|C{1.1cm}|C{1.4cm}|C{2.3cm}|C{2cm}|C{1cm}|C{1.8cm}|C{2.5cm}|}
    \hline
    Layer & Input Channels & Strategy & Total Multiplications & Tasks & Channels/ Task & Multiplications/ Task  \\
    \hline
"""

TABLE3_TAIL = r"""    \hline
    \end{tabular}

\end{table*}
"""

TABLE4_HEAD = r"""\begin{table}[!ht]
  \caption{NoC traffic of the manual and communication-aware mappings, under XY routing. Red.: reduction. Traffic $\times$ hops sums, over all messages, the message size times its number of hops.}
  \label{tab:mapping_traffic}
   \renewcommand{\arraystretch}{1.25} 
  \centering
  \footnotesize
  \setlength{\tabcolsep}{4pt}
    \begin{tabular}{|l|r|r|r|}
    \hline
    \textbf{Metric} & \textbf{Manual} & \textbf{Comm.-aware} & \textbf{Red.} \\
    \hline \hline
"""

TABLE4_TAIL = r"""    \hline
    \end{tabular}
\end{table}
"""

TABLE5_HEAD = r"""\begin{table}[!ht]
  \caption{Single-core cycles per layer ($\times 10^6$), with the RVV speedup over the scalar core in parentheses. Conv~1, Conv~2, and Conv~5 include their max pooling, and every layer includes its ReLU.}
  \label{tab:alexnet-timing}
   \renewcommand{\arraystretch}{1.25} 
  \centering
  \small
  \setlength{\tabcolsep}{3pt}
  \resizebox{\columnwidth}{!}{%
    \begin{tabular}{|l|r|r|r|r|}
    \hline
    \textbf{Layer} & \textbf{Scalar} & \textbf{VLEN 64} & \textbf{VLEN 128} & \textbf{VLEN 256} \\
    \hline \hline
"""

TABLE5_TAIL = r"""    \hline
    \end{tabular}
  }
\end{table}
"""

TABLE6_HEAD = r"""\begin{table}[!ht]
  \caption{Cycles and speedups of the complete inference. Speedups: \textit{Single}, single core over the scalar single core. \textit{Many}, manycore over the single core with the same PE. \textit{Combined}, manycore over the scalar single core. \textit{Area}: core area $A$ relative to the scalar core~\cite{Nunes:iscas}. $S/\sqrt{A}$: speedup over Pollack's rule for a core of area $A$ (single) or $16A$ (manycore).}
  \label{tab:speedups}
   \renewcommand{\arraystretch}{1.25}
  \centering
  \small
  \setlength{\tabcolsep}{3pt}
  \resizebox{\columnwidth}{!}{%
    \begin{tabular}{|l|r|r|r|r|r|r|r|r|}
    \hline
    \multirow{2}{*}{\textbf{PE}} & \multicolumn{2}{c|}{\textbf{Cycles} ($\times 10^6$)  } & \multicolumn{3}{c|}{\textbf{Speedup} ($S$)} & \multirow{2}{*}{\textbf{Area}} & \multicolumn{2}{c|}{$S/\sqrt{A}$} \\
    \cline{2-6} \cline{8-9}
     & \textit{Single} & \textit{Many} & \textit{Single} & \textit{Many} & \textit{Combined} & $A$ & \textit{Single} & \textit{Many} \\
    \hline \hline
"""

TABLE6_TAIL = r"""    \hline
    \end{tabular}
  }
\end{table}
"""

FIGURE3_HEAD = r"""% Generated by results/generate.py.
\begin{figure}[!ht]
\centering
\definecolor{mapL1w}{HTML}{90CAF9}\definecolor{mapL1a}{HTML}{1E88E5}%
\definecolor{mapL2w}{HTML}{EF9A9A}\definecolor{mapL2a}{HTML}{E53935}%
\definecolor{mapL3w}{HTML}{A5D6A7}\definecolor{mapL3a}{HTML}{2E7D32}%
\definecolor{mapL4w}{HTML}{CE93D8}\definecolor{mapL4a}{HTML}{8E24AA}%
\definecolor{mapL5w}{HTML}{FFF59D}\definecolor{mapL5a}{HTML}{F9A825}%
\definecolor{mapF6}{HTML}{80DEEA}\definecolor{mapF7}{HTML}{FFCC80}\definecolor{mapF8}{HTML}{BCAAA4}%
\definecolor{mapMgr}{HTML}{D0D0D0}\definecolor{mapFree}{HTML}{F0F0F0}%
\definecolor{mapFrame}{HTML}{444444}%
% \mapBox{x0}{top}{color}{title}{subtitle}: task box (original units, y grows downward)
\def\mapBox#1#2#3#4#5{%
  \fill[#3, rounded corners=0.45pt] (#1,#2) rectangle ++(250.5,68.5);
  \draw[black, draw opacity=0.125, line width=0.15pt, rounded corners=0.45pt] (#1,#2) rectangle ++(250.5,68.5);
  \node[anchor=base west, inner sep=0pt, font=\sffamily\bfseries\fontsize{6.5}{7}\selectfont] at ([shift={(12,30)}]#1,#2) {#4};
  \node[anchor=base west, inner sep=0pt, font=\sffamily\bfseries\tiny] at ([shift={(12,59)}]#1,#2) {#5};}
% \mapTile{X}{Y}{color1}{title1}{subtitle1}{color2}{title2}{subtitle2}{color3}{title3}{subtitle3}
\def\mapTile#1#2#3#4#5#6#7#8#9{%
  \pgfmathsetmacro{\maptx}{87.6+273.65*#1}\pgfmathsetmacro{\mapty}{26.0+242.25*(3-#2)}%
  \fill[white, rounded corners=0.6pt] (\maptx,\mapty) rectangle ++(266.4,235.0);
  \draw[mapFrame, line width=0.4pt, rounded corners=0.6pt] (\maptx,\mapty) rectangle ++(266.4,235.0);
  \node[anchor=base east, inner sep=0pt, text=black!60, font=\ttfamily\fontsize{4}{4}\selectfont] at ([shift={(254,17)}]\maptx,\mapty) {#1$\times$#2};
  \mapBox{\maptx+7.9}{\mapty+22}{#3}{#4}{#5}%
  \mapBox{\maptx+7.9}{\mapty+91.9}{#6}{#7}{#8}%
  \mapBoxThird{#9}}
% the third box's 3 arguments follow \mapTile (TeX macros take at most 9)
\def\mapBoxThird#1#2#3{\mapBox{\maptx+7.9}{\mapty+161.8}{#1}{#2}{#3}}
\begin{tikzpicture}[x={0.000824\linewidth}, y={-0.000824\linewidth}]
"""

FIGURE3_TAIL = r"""% Axis labels
\foreach \c in {0,1,2,3} {
  \node[font=\sffamily\bfseries\scriptsize] at (220.8+273.65*\c, 1021.6) {X = \c};
  \node[font=\sffamily\bfseries\scriptsize, rotate=90] at (40.3, 870.25-242.25*\c) {Y = \c};
}
\end{tikzpicture}
\caption{Communication-aware task mapping of AlexNet in the 4$\times$4 manycore. Each PE hosts up to three tasks, and colors identify the layer of each task. The mapper runs on PE 0$\times$0. The $FC_6$ tasks run during the convolution layers, and the $FC_7$ and $FC_8$ tasks after them.}
\label{fig:mapping}
\end{figure}
"""

FIGURE4_HEAD = r"""% Generated by results/generate.py.
\begin{figure*}[!t]
\centering
\definecolor{nocL1w}{HTML}{90CAF9}\definecolor{nocL1a}{HTML}{1E88E5}%
\definecolor{nocL2w}{HTML}{EF9A9A}\definecolor{nocL2a}{HTML}{E53935}%
\definecolor{nocL3w}{HTML}{A5D6A7}\definecolor{nocL3a}{HTML}{2E7D32}%
\definecolor{nocL4w}{HTML}{CE93D8}\definecolor{nocL4a}{HTML}{8E24AA}%
\definecolor{nocL5w}{HTML}{FFF59D}\definecolor{nocL5a}{HTML}{F9A825}%
\definecolor{nocPE}{HTML}{DAE8FC}\definecolor{nocPEb}{HTML}{6C8EBF}%
\definecolor{nocFlow}{HTML}{D50000}%
% Geometry (units scale with \linewidth): router side 30, pitch 43, panel width 174, panel row pitch 190
% \nocOrg{panel}{X}{Y}: sets \nocx, \nocy to the lower-left corner of router XxY of the panel
\def\nocOrg#1#2#3{\pgfmathsetmacro{\nocx}{174*mod(#1,3)+7.5+43*(#2)}\pgfmathsetmacro{\nocy}{43*(#3)-190*floor(#1/3)}}
% \nocPE{panel}{X}{Y}: router square with its X x Y label
\def\nocPE#1#2#3{\nocOrg{#1}{#2}{#3}%
  \filldraw[fill=nocPE, draw=nocPEb, line width=0.4pt] (\nocx,\nocy) rectangle ++(30,30);
  \node[font=\sffamily\fontsize{4.5}{5}\selectfont, inner sep=0pt] at (\nocx+15,\nocy+26.5) {#2$\times$#3};}
% \nocTask{panel}{X}{Y}{color}{label}: task placed on a router
\def\nocTask#1#2#3#4#5{\nocOrg{#1}{#2}{#3}%
  \node[fill=#4, draw=black!50, line width=0.2pt, rounded corners=0.6pt, minimum width=27\nocu, minimum height=18\nocu, inner sep=0pt, font=\tiny, align=center] at (\nocx+15,\nocy+12) {#5};}
% \nocTaskTwo{panel}{X}{Y}{color1}{label1}{color2}{label2}: two tasks on one router (upper, lower)
\def\nocTaskTwo#1#2#3#4#5#6#7{\nocOrg{#1}{#2}{#3}%
  \node[fill=#4, draw=black!50, line width=0.2pt, rounded corners=0.6pt, minimum width=27\nocu, minimum height=10.5\nocu, inner sep=0pt, font=\fontsize{4}{4.5}\selectfont] at (\nocx+15,\nocy+16.8) {#5};
  \node[fill=#6, draw=black!50, line width=0.2pt, rounded corners=0.6pt, minimum width=27\nocu, minimum height=10.5\nocu, inner sep=0pt, font=\fontsize{4}{4.5}\selectfont] at (\nocx+15,\nocy+5.7) {#7};}
% Black links: east (upper) and west (lower) arrows; north (right) and south (left) arrows
\def\nocLinks#1{%
  \foreach \X in {0,1,2} \foreach \Y in {0,1,2,3} {\nocOrg{#1}{\X}{\Y}%
    \draw[-stealth, line width=0.3pt] (\nocx+30.5,\nocy+20.4) -- (\nocx+42.5,\nocy+20.4);
    \draw[-stealth, line width=0.3pt] (\nocx+42.5,\nocy+9.6) -- (\nocx+30.5,\nocy+9.6);}
  \foreach \X in {0,1,2,3} \foreach \Y in {0,1,2} {\nocOrg{#1}{\X}{\Y}%
    \draw[-stealth, line width=0.3pt] (\nocx+20.4,\nocy+30.5) -- (\nocx+20.4,\nocy+42.5);
    \draw[-stealth, line width=0.3pt] (\nocx+9.6,\nocy+42.5) -- (\nocx+9.6,\nocy+30.5);}}
% Red flows on one link: {panel}{X}{Y}{packets}{line width}; (X,Y) is the source router
\def\flowE#1#2#3#4#5{\nocOrg{#1}{#2}{#3}%
  \draw[-stealth, nocFlow, line width=#5pt] (\nocx+30.5,\nocy+20.4) -- (\nocx+42.5,\nocy+20.4)
    node[midway, above, inner sep=0.6pt, font=\sffamily\bfseries\fontsize{4.5}{5}\selectfont] {#4};}
\def\flowW#1#2#3#4#5{\nocOrg{#1}{#2-1}{#3}%
  \draw[-stealth, nocFlow, line width=#5pt] (\nocx+42.5,\nocy+9.6) -- (\nocx+30.5,\nocy+9.6)
    node[midway, below, inner sep=0.6pt, font=\sffamily\bfseries\fontsize{4.5}{5}\selectfont] {#4};}
\def\flowN#1#2#3#4#5{\nocOrg{#1}{#2}{#3}%
  \draw[-stealth, nocFlow, line width=#5pt] (\nocx+20.4,\nocy+30.5) -- (\nocx+20.4,\nocy+42.5)
    node[midway, right, inner sep=0.8pt, font=\sffamily\bfseries\fontsize{4.5}{5}\selectfont] {#4};}
\def\flowS#1#2#3#4#5{\nocOrg{#1}{#2}{#3-1}%
  \draw[-stealth, nocFlow, line width=#5pt] (\nocx+9.6,\nocy+42.5) -- (\nocx+9.6,\nocy+30.5)
    node[midway, left, inner sep=0.8pt, font=\sffamily\bfseries\fontsize{4.5}{5}\selectfont] {#4};}
\ifdefined\nocu\else\newlength{\nocu}\fi\setlength{\nocu}{0.0019157\linewidth}% 1 unit = \linewidth/522
\begin{tikzpicture}[x=\nocu, y=\nocu]
% Panels: routers, links, titles, and separators
\foreach \P/\T in {0/(a),1/(b),2/(c)} {
  \foreach \X in {0,1,2,3} \foreach \Y in {0,1,2,3} {\nocPE{\P}{\X}{\Y}}
  \nocLinks{\P}
  \pgfmathsetmacro{\nocty}{170-190*floor(\P/3)}
  \node[font=\small\bfseries] at ({174*mod(\P,3)+87},\nocty) {\T};
}
\foreach \R in {0} {
  \draw[line width=0.6pt] (174,-6-190*\R) -- (174,176-190*\R);
  \draw[line width=0.6pt] (348,-6-190*\R) -- (348,176-190*\R);
}
%
"""

FIGURE4_TAIL = r"""\end{tikzpicture}
\caption{Communication of Conv~1 and Conv~2 in the mapping of Figure~\ref{fig:mapping}, with XY routing and row streaming. Red arrows represent communications, and the number on each link gives the packets transmitted through it. Colors identify the layer of each task. (a)~The $\PSs$ instances of Conv~1 send one partial output row per packet to $Acc$. (b)~$Acc$ sends each $\PSm$ instance of Conv~2 its block of input channels, one pooled row per packet. (c)~The $\PSm$ instances of Conv~2 send one partial output row per packet to $Acc$. In (a) and (c), one $PS$ instance shares its PE with the accumulator, so that pair uses no link. Conv~3 to Conv~5 follow the same pattern.}
\label{fig:comm}
\end{figure*}
"""

FIGURE5_HEAD = r"""% Generated by results/generate.py.
\begin{figure*}[!t]
\centering
\begin{minipage}[t]{\columnwidth}
\centering
\begin{tikzpicture}[
lbl/.style={font=\scriptsize, inner sep=0.8pt, fill=white, fill opacity=0.85, text opacity=1},
lblC/.style={lbl, text=green!50!black},
lblA/.style={lbl, text=blue},
lblB/.style={lbl, text=red}]
\begin{axis}[
width=\columnwidth, height=6.5cm,
symbolic x coords={Conv 1,Conv 2,Conv 3,Conv 4,Conv 5,FCs},
xtick=data,
enlarge x limits={value=0.2,lower},
ymin=0, ymax=12,
ytick={0,2,4,6,8,10,12},
ylabel={Accumulated clock cycles ($\times 10^9$)},
label style={font=\small},
tick label style={font=\small},
xticklabel style={font=\footnotesize},
ymajorgrids,
grid style={dotted,gray!60},
legend style={at={(0.03,0.97)}, anchor=north west, font=\footnotesize, draw=none, fill=none},
legend cell align=left,
clip=false,
]
"""

FIGURE5_MIDDLE = r"""\end{axis}
\end{tikzpicture}
\par\vspace{2pt}{\small (a) Single core}
\end{minipage}\hfill
\begin{minipage}[t]{\columnwidth}
\centering
\begin{tikzpicture}[
lbl/.style={font=\scriptsize, inner sep=0.8pt, fill=white, fill opacity=0.85, text opacity=1},
lblS/.style={lbl, text=black}, lblC/.style={lbl, text=green!50!black},
lblA/.style={lbl, text=blue}, lblB/.style={lbl, text=red}]
\begin{axis}[
width=\columnwidth, height=6cm,
symbolic x coords={Conv 1,Conv 2,Conv 3,Conv 4,Conv 5,FCs},
xtick=data,
enlarge x limits={value=0.2,lower},
ymin=0, ymax=1.4,
ytick={0,0.2,0.4,0.6,0.8,1,1.2,1.4},
yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=1},
ylabel={Accumulated clock cycles ($\times 10^9$)},
label style={font=\small},
tick label style={font=\small},
xticklabel style={font=\footnotesize},
ymajorgrids,
grid style={dotted,gray!60},
legend style={at={(0.03,0.97)}, anchor=north west, font=\scriptsize, draw=none, fill=none},
legend cell align=left,
clip=false,
]
"""

FIGURE5_TAIL = r"""\end{axis}
\end{tikzpicture}
\par\vspace{2pt}{\small (b) 4$\times$4 manycore}
\end{minipage}
\caption{Accumulated clock cycles through the layers. (a) Single core, with labels giving the speedup over the scalar single core. (b) 4$\times$4 manycore, with labels giving the speedup over the scalar manycore. In (b), the layers overlap, so each point is the cycle at which the layer completes.}
\label{fig:acc_cycles}
\end{figure*}
"""

FIGURE6_HEAD = r"""% Generated by results/generate.py. Needs \usepgfplotslibrary{groupplots}.
\begin{figure}[!ht]
\centering
\definecolor{c0}{HTML}{1E88E5}\definecolor{c1}{HTML}{E53935}\definecolor{c2}{HTML}{2E7D32}\definecolor{c3}{HTML}{8E24AA}\definecolor{c4}{HTML}{F9A825}\definecolor{c5}{HTML}{00ACC1}%
\begin{tikzpicture}
\begin{groupplot}[
group style={group size=1 by 4, vertical sep=0.9cm},
width=\columnwidth, height=3.1cm,
ymin=0.4, ymax=6.6, y dir=reverse,
ytick={1,2,3,4,5,6}, yticklabels={Conv 1,Conv 2,Conv 3,Conv 4,Conv 5,FCs},
xmin=0,
label style={font=\scriptsize}, tick label style={font=\scriptsize},
title style={font=\footnotesize, yshift=-1ex},
xmajorgrids, grid style={dotted,gray!60},
]
"""

FIGURE6_TAIL = r"""\end{groupplot}
\end{tikzpicture}
\caption{Execution timeline of the layers in the 4$\times$4 manycore, with the FC layers split over 16 tasks and $FC_6$ fed with the pooled output of Conv~5 row by row. Each bar spans from the first computation of a layer's tasks to the end of its accumulator (Conv) or of the last $FC_8$ task (FCs). With row streaming, the execution of the five convolution layers overlaps.}
\label{fig:timeline}
\end{figure}
"""

FIGURE7_HEAD = r"""% Generated by results/generate.py.
\begin{figure}[!t]
\centering
\definecolor{s1}{HTML}{257DE0}\definecolor{s2}{HTML}{F47230}\definecolor{s3}{HTML}{00B894}\definecolor{s4}{HTML}{F2A600}\definecolor{s5}{HTML}{EE7FAC}%
\pgfplotsset{brk/.style={
  xbar stacked, bar width=7pt,
  width=\columnwidth, height=6.6cm,
  y dir=reverse, ymin=0.3, ymax=14.7,
  ytick={@YTICKS@},
  yticklabels={@YLABELS@},
  xmin=0,
  every axis plot/.append style={draw=white, line width=0.5pt},
  label style={font=\scriptsize}, tick label style={font=\scriptsize},
  xmajorgrids, grid style={dotted,gray!60}, axis on top=false,
  xlabel={Cycles ($\times 10^6$, average per task)},
  scaled x ticks=false,
}}
\begin{tikzpicture}
\begin{axis}[brk, xmax=@XMAX@, xtick distance=50,
  legend to name=brkleg, legend columns=5,
  legend style={font=\scriptsize, draw=none, /tikz/every even column/.append style={column sep=3pt}},
  legend image code/.code={\fill[#1] (0cm,-0.08cm) rectangle (0.2cm,0.08cm);}]
"""

FIGURE7_TAIL = r"""\legend{Comp., Ready, Blocked (recv.), Blocked (send), Other}
\end{axis}
\end{tikzpicture}

\pgfplotslegendfromname{brkleg}
\caption{Time of each task group in the 4$\times$4 manycore with VLEN~256 PEs, from the start of the application to the task's last step (average per task). \textit{Comp.}: the task computes; \textit{Ready}: it could run, but another task of its PE is computing; \textit{Blocked (recv.)} and \textit{Blocked (send)}: it waits for a message or for its consumer to receive one; \textit{Other}: kernel (system calls, interrupts, and scheduling).}
\label{fig:breakdown}
\end{figure}
"""

if __name__ == "__main__":
    main()
