# Structural identifiability of plain Model 3 (no climate) with StructuralIdentifiability.jl.
#
# Model: src/odecore/functions_m3.py -- Lizarralde-Bejarano 2020's
# adult-only Model 3, Eq. 3: 7 states (Ms, Me, Mi, Hs, He, Hi, Hr).
#
# The cumulative tracker C_H (their `Hit`, added on p.12 only so the model can be fitted to
# cumulative counts) is NOT a state here. C_H only accumulates theta_h * He and nothing in the
# RHS reads it, so observing cumulative cases is equivalent to observing the weekly incidence
# theta_h * He directly (C_H(0) is just a constant offset), and C_H(0) = 1.0 cannot change the
# identifiability of anything else. The output below is therefore that incidence.
#
# Setup, chosen to match how the model is actually run:
#   - Unknowns: the 7 rates that are learnable (Lambda, mu_m, theta_m, beta_m, theta_h, beta_h,
#     gamma_h) and, by the package's default, every initial condition (Ms0, Me0, Mi0, Hs0, He0,
#     Hi0, Hr0 -- the 7 learnable ICs). The tool reports each STATE as identifiable or not; a
#     state's value at t=0 is its initial condition.
#   - Fixed: mu_h = 0.0004 (a numeric constant here, not an unknown), as in functions_m3.py.
#   - Observed output: y = theta_h * He (weekly incidence; see above).
#
# Prediction to test (derived by hand from the RHS, not yet confirmed): (Ms, Me, Mi, Lambda) enter
# the mosquito equations linearly and the human equations only through Mi/M, so scaling all four by
# a constant leaves the output unchanged -- one flat direction, matching Lizarralde's Table 5
# (Lambda, Me0, Ms0, Mi0 non-identifiable; fixing Me0 alone suffices).
#
# Run from the repo root:
#   julia julia/structural_m3_plain.jl                # local, then global identifiability
#   julia julia/structural_m3_plain.jl --local-only   # fast local check only
#   julia julia/structural_m3_plain.jl --functions    # also list identifiable functions
#   julia julia/structural_m3_plain.jl --fix-lambda   # Lambda fixed to 1 (breaks the scale symmetry)
#   julia julia/structural_m3_plain.jl --fix Lam=1 --fix bm=0.2   # fix any parameters, then test the rest
#
# GLOBAL IDENTIFIABILITY IS TOO EXPENSIVE with this tool on this model (16 GB machine): the global
# step never finished. With --fix-lambda (the smaller problem) a run with no time cap was killed
# by a 10 GB memory cap after 2 h 53 min, still in the first stage (input-output equations by
# determinant expansion, elimination.jl:24-43), with memory still growing.
# Use --local-only (about 13 s) unless the model is reduced first.
# --fix-lambda removes the scale symmetry by making Lambda a known constant.

using Dates
using StructuralIdentifiability

# Run header, so a saved output file records what produced it.
println("# structural_m3_plain.jl  ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
println("# Julia ", VERSION, ", StructuralIdentifiability.jl ", pkgversion(StructuralIdentifiability))
println("# flags: ", isempty(ARGS) ? "(none)" : join(ARGS, " "))
println()
flush(stdout)

fix_lambda = "--fix-lambda" in ARGS
recruitment = fix_lambda ? "(1 // 1)" : "Lam"

# The equations are kept as text so `recruitment` is the only thing that differs between the two
# variants. mu_h = 0.0004 is written as 1 // 2500.
model_text = """
    Ms'(t) = $recruitment - bm * Hi(t) / (Hs(t) + He(t) + Hi(t) + Hr(t)) * Ms(t) - mum * Ms(t),
    Me'(t) = bm * Hi(t) / (Hs(t) + He(t) + Hi(t) + Hr(t)) * Ms(t) - (thm + mum) * Me(t),
    Mi'(t) = thm * Me(t) - mum * Mi(t),
    Hs'(t) = (1 // 2500) * (Hs(t) + He(t) + Hi(t) + Hr(t)) -
             bh * Mi(t) / (Ms(t) + Me(t) + Mi(t)) * Hs(t) - (1 // 2500) * Hs(t),
    He'(t) = bh * Mi(t) / (Ms(t) + Me(t) + Mi(t)) * Hs(t) - (thh + 1 // 2500) * He(t),
    Hi'(t) = thh * He(t) - (gh + 1 // 2500) * Hi(t),
    Hr'(t) = gh * Hi(t) - (1 // 2500) * Hr(t),
    y(t) = thh * He(t)
"""
# --fix NAME=VALUE (repeatable): make an unknown PARAMETER a known constant and re-test the rest,
# as Lizarralde 2020 did by fixing Me0. Initial conditions cannot be fixed this way: the package's
# known_ic option is experimental and, on the plain model, ran past 5 minutes with the same slow
# elimination as the global test. Because (Ms, Me, Mi, Lambda) form one scale-symmetry orbit
# (verified numerically), fixing Lambda has the same effect as fixing Ms0, Me0 or Mi0.
fixed = Dict{String,String}()
for (i, arg) in enumerate(ARGS)
    if arg == "--fix"
        name, value = split(ARGS[i + 1], "=")
        fixed[String(name)] = string(rationalize(parse(Float64, value)))
    end
end
for (name, value) in fixed
    global model_text = replace(model_text, Regex("\\b" * name * "\\b") => "(" * value * ")")
end

ode = eval(Meta.parse("@ODEmodel(" * model_text * ")"))

println("Model 3 (plain), ", fix_lambda ? "Lambda fixed to 1" : "Lambda unknown", ": output y = theta_h * He\n")
isempty(fixed) || println("Also fixed: ", join(["$k = $v" for (k, v) in fixed], ", "), "\n")

println("== Local identifiability ==")
local_res = assess_local_identifiability(ode)
for (f, v) in local_res
    println("  ", rpad(string(f), 10), v ? "locally identifiable" : "NOT identifiable")
end
flush(stdout)

if "--local-only" in ARGS
    println("\n== Global identifiability: not run (--local-only) ==")
else
    println("\n== Global identifiability (started ", Dates.format(now(), "HH:MM:SS"), ") ==")
    flush(stdout)
    global_res = assess_identifiability(ode)
    for (f, v) in global_res
        println("  ", rpad(string(f), 10), v)
    end
    println("# global finished ", Dates.format(now(), "HH:MM:SS"))
end

if "--functions" in ARGS
    println("\n== Identifiable functions of parameters and initial conditions ==")
    for f in find_identifiable_functions(ode, with_states = true)
        println("  ", f)
    end
end
