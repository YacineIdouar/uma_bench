import statistics
import uma_bench as ub

o = ub.Options()
o.window = 64 * 1024
o.seconds = o.warm_up = 0.02
o.rounds = 1
trial = ub.measure(ub.Kind.IDLE, o).rows[0].trial
assert statistics.median(trial.latency_ns) > 0
s = ub.Sweep()
s.placements = ["all:1"]
s.cpu_ops = [ub.CpuOp.read]
s.seconds = s.warm_up = 0.01
s.rounds = 1
s.bytes = 1024 * 1024
result = ub.saturation(s)
assert result.peaks[0].enough == 1
assert ub.find_saturation(result.points)[0].peak > 0
