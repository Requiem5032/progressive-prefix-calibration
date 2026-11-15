# Structural identifiability of climate-forced Model 3 with StructuralIdentifiability.jl.
#
# Model: src/odecore/functions_m3_climate.py -- the plain Model 3 of
# structural_m3_plain.jl with recruitment and adult mortality made climate-dependent:
#   Lambda(t) = Lambda_base * g(T) * h(R),  g(T) = exp(-a_Lambda (T - 27)^2),
#                                           h(R) = (1 + s_Lambda) E / (E + s_Lambda),
#                                           E    = exp(-r_Lambda (R - 10)^2)
#   mu_m(t)   = c_M (T - 28)^2 + 0.28
# Fixed constants (functions_m3_climate.py:135-142): T_Lambda_max = 27, R_Lambda = 10,
# T_M_min = 28, d_M = 0.28, mu_h = 0.0004. As in structural_m3_plain.jl, C_H is not a state and
# the output is the weekly incidence theta_h * He.
#
# Temperature T(t) and rainfall R(t) are KNOWN INPUTS. The tool needs a rational model, and
# exp(-a (T-27)^2) is not rational in the parameter a, so the two exponentials are written as
# auxiliary states with their own ODEs:
#   gT' = -a * 2 (T - 27) * T' * gT      (gT stands for g(T))
#   Eg' = -r * 2 (R - 10) * R' * Eg      (Eg stands for E)
# T' and R' are declared as two more known inputs (Td, Rd); the tool treats every input as an
# independent generic function, which is a slight relaxation (Td is really the derivative of T).
#
# READING THE RESULT -- this is a relaxation, so the two verdicts are not symmetric:
#   - gT(0) and Eg(0) are unknown initial conditions here; in the real model they are fixed by a
#     and r (gT(0) = exp(-a (T(0)-27)^2)). Freeing them adds freedom.
#   - "identifiable" for a parameter (a, r, s, c_M, ...) therefore carries over to the real
#     model; "NOT identifiable" is only suggestive. gT(0) multiplies Lambda_base, so those two are
#     confounded here as an artifact of the relaxation, on top of the real scale symmetry.
#   - The verdict is for GENERIC inputs. Real T(t), R(t) are smooth, seasonal and correlated, so
#     what a given location's forcing can actually resolve is a separate (practical) question.
#
# Run from the repo root:
#   julia julia/structural_m3_climate.jl --local-only --fix-lambda   # recommended first run
#   julia julia/structural_m3_climate.jl --local-only                # Lambda_base unknown
#   julia julia/structural_m3_climate.jl --local-only --fix-lambda --fix sL=2   # also fix s_Lambda
# Global identifiability was already too expensive on the plain model (see structural_m3_plain.jl),
# so this script is meant to be run with --local-only.

using Dates
using StructuralIdentifiability

println("# structural_m3_climate.jl  ", Dates.format(now(), "yyyy-mm-dd HH:MM"))
println("# Julia ", VERSION, ", StructuralIdentifiability.jl ", pkgversion(StructuralIdentifiability))
println("# flags: ", isempty(ARGS) ? "(none)" : join(ARGS, " "))
println()
flush(stdout)

fix_lambda = "--fix-lambda" in ARGS
lam_base = fix_lambda ? "(1 // 1)" : "LamB"

# Text templates so the equations are written once. mu_h = 0.0004 = 1 // 2500, d_M = 0.28 = 7 // 25.
mu = "(cM * (T(t) - 28)^2 + 7 // 25)"
H = "(Hs(t) + He(t) + Hi(t) + Hr(t))"
M = "(Ms(t) + Me(t) + Mi(t))"

model_text = """
    gT'(t) = -aL * 2 * (T(t) - 27) * Td(t) * gT(t),
    Eg'(t) = -rL * 2 * (R(t) - 10) * Rd(t) * Eg(t),
    Ms'(t) = $lam_base * gT(t) * (1 + sL) * Eg(t) / (Eg(t) + sL) - bm * Hi(t) / $H * Ms(t) - $mu * Ms(t),
    Me'(t) = bm * Hi(t) / $H * Ms(t) - (thm + $mu) * Me(t),
    Mi'(t) = thm * Me(t) - $mu * Mi(t),
    Hs'(t) = (1 // 2500) * $H - bh * Mi(t) / $M * Hs(t) - (1 // 2500) * Hs(t),
    He'(t) = bh * Mi(t) / $M * Hs(t) - (thh + 1 // 2500) * He(t),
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

println("Model 3 + climate, ", fix_lambda ? "Lambda_base fixed to 1" : "Lambda_base unknown",
        ": inputs T, Td, R, Rd; output y = theta_h * He\n")
isempty(fixed) || println("Also fixed: ", join(["$k = $v" for (k, v) in fixed], ", "), "\n")

println("== Local identifiability (started ", Dates.format(now(), "HH:MM:SS"), ") ==")
flush(stdout)
local_res = assess_local_identifiability(ode)
for (f, v) in local_res
    println("  ", rpad(string(f), 10), v ? "locally identifiable" : "NOT identifiable")
end
println("# local finished ", Dates.format(now(), "HH:MM:SS"))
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
