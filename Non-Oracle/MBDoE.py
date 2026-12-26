from time import perf_counter
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize


# Helper: Safe square root to prevent NaN when A touches -1e-15 near depletion
def safe_sqrt(x):
  return np.sqrt(np.maximum(x, 0.0))

# Helper: Compile symbolic string ONCE before solving ODEs (much faster than eval)
def compile_rate_func(equation_list):
  eq_str = str(equation_list[0])
  # Replace 'sqrt' with 'safe_sqrt' and variables with state vector z
  eq_str = (eq_str.replace("sqrt", "safe_sqrt").replace("A", "z[0]").replace("B", "z[1]").replace("C", "z[2]"))
  code = compile(eq_str, "<string>", "eval")
  return lambda z: eval(code, {"safe_sqrt": safe_sqrt, "np": np}, {"z": z})

def SR_model(z0, rate_func, t, t_eval_d):
  def nest(t, z):
    # Prevent numerical noise from pushing concentrations negative
    z_safe = np.maximum(z, 0)
    r = rate_func(z_safe)

    # Guard against poles/singularities (denominator == 0)
    if not np.isfinite(r) or abs(r) > 1e6:
      return [0, 0, 0]

    dAdt = -0.5 * r
    dBdt = -1 * r
    dCdt = 1 * r
    return [dAdt, dBdt, dCdt]

  sol = solve_ivp(nest, t, z0, method="BDF", t_eval=t_eval_d, rtol=1e-7, atol=1e-9,)

  # If solver aborted early or produced NaNs, return None
  if not sol.success or sol.y.shape[1] != len(t_eval_d):
    return None
  return sol.y

def MBDoE(ic, time, rate_func_1, rate_func_2):
  SR_thing_1 = SR_model(ic, rate_func_1, [0, np.max(time)], time)
  SR_thing_2 = SR_model(ic, rate_func_2, [0, np.max(time)], time)

  # Penalize any initial condition that causes a mathematical singularity/crash
  if SR_thing_1 is None or SR_thing_2 is None:
    return 1e6  # Large positive penalty since we are minimizing negative difference

  diff = SR_thing_1 - SR_thing_2
  if not np.all(np.isfinite(diff)):
    return 1e6

  return -np.sum(diff**2)

def Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2):
  # Pre-compile the symbolic expressions once
  rate_func_1 = compile_rate_func(sym_model_1)
  rate_func_2 = compile_rate_func(sym_model_2)

  localsol = np.empty([multistart, number_parameters])
  localval = np.empty([multistart, 1])
  bounds = [(lower_bound[i], upper_bound[i]) for i in range(len(lower_bound))]

  for i in range(multistart):
    x0 = np.random.uniform(lower_bound, upper_bound, size=number_parameters)
    res = minimize(to_opt, x0, args=(time, rate_func_1, rate_func_2), method="Powell", bounds=bounds)
    localsol[i] = res.x
    localval[i] = res.fun

  minindex = np.argmin(localval)
  return localval[minindex], localsol[minindex]

# Setting parameters for the optimization routine
multistart = 20
number_parameters = 3
lower_bound = np.array([0.5, 0.5, 0])
upper_bound = np.array([5, 5, 2])
timesteps = 15
time = np.linspace(0, 10, timesteps)

# Models

start_time = perf_counter()
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, MBDoE, time, sym_model_1, sym_model_2)
elapsed_time = perf_counter() - start_time

print("Optimal experiment: ", opt_param)
print("Max squared difference: ", -opt_val[0])
print(f"Elapsed time: {elapsed_time:.6f} s")