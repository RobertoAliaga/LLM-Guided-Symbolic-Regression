# Import packages
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
#np.random.seed(1998)

# Symbolic regression (SR) model function to solve ODEs defined by the SR models.
def SR_model(z0, equation, t, t_eval_d):
    # 'z0' is the initial condition, 'equations' are the model equations, 't' is the time interval,
    # and 't_eval' are the time points at which to evaluate the solution.

    # Replace species symbols in equations with corresponding state variables.
    equation = str(equation[0])  # Assuming equation is a list with one string element.
    equation = equation.replace("NO", "z[0]").replace("Ni", "z[1]").replace("Ox", "z[2]")

    def nest(t, z):
        # Nested function to evaluate the ODE system.
        dNOdt = (-1) * eval(equation)
        dNidt = (1) * eval(equation)
        dOxdt = (0.5) * eval(equation)
        dzdt = [dNOdt, dNidt, dOxdt]
        return dzdt

    # Solve the ODE system using scipy's solve_ivp.
    sol = solve_ivp(nest, t, z0, method="RK45", t_eval=t_eval_d)  
    return np.array(sol.y)

def MBDoE(ic, time, sym_model_1, sym_model_2):
    # Function for Model-Based Design of Experiments (MBDoE).
    # 'ic' is the initial condition, 'time' is the time points, and 'sym_model_1' and 'sym_model_2' are the models.

    # Solve the ODEs for each model.
    SR_thing_1 = SR_model(ic, sym_model_1, [0, np.max(time)], list(time))
    SR_thing_2 = SR_model(ic, sym_model_2, [0, np.max(time)], list(time))

    # Reshape the output and calculate the difference between the two models.
    difference = -np.sum((SR_thing_1 - SR_thing_2)**2)
    return difference

def Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2):
    # Function to perform optimization with multiple starting points.
    # 'multistart' is the number of starting points, and 'number_parameters' is the number of parameters in the model.

    localsol = np.empty([multistart, number_parameters])
    localval = np.empty([multistart, 1])
    bounds = [(lower_bound[i], upper_bound[i]) for i in range(len(lower_bound))]
    
    for i in range(multistart):
        # Generate a random initial condition and perform optimization.
        x0 = np.random.uniform(lower_bound, upper_bound, size=number_parameters)
        res = minimize(to_opt, x0, args=(time, sym_model_1, sym_model_2), method='L-BFGS-B', bounds=bounds)
        localsol[i] = res.x
        localval[i] = res.fun

    # Find the best solution among all starts.
    minindex = np.argmin(localval)
    return localval[minindex], localsol[minindex]

# Setting parameters for the optimization routine.
multistart = 20
number_parameters = 3
lower_bound = np.array([5, 0.1, 0.1])
upper_bound = np.array([10, 2, 3])
to_opt = MBDoE
timesteps = 15
time = np.linspace(0, 10, timesteps)

# Define symbolic models. 

#sym_model_1 = ["(Ni*(0.37517586*NO - 0.020757675)*(Ox**3 + 0.06096898) + 0.06373844*Ni - 0.021653207)/(Ni*(Ox**3 + 0.06096898))"]
#sym_model_2 = ["(0.39874777*NO - 0.07553986 + 0.1113868/Ni)"]

#sym_model_1 = ["((0.3935689*NO - 0.07066977)*(Ni + Ox) + 0.13717149)/(Ni + Ox)"]
#sym_model_2 = ["((0.38532653*NO - 0.04805076)*(Ox + 0.15140824) + 0.053485394)/(Ox + 0.15140824)"]

#sym_model_1 = ["0.391613656210438*NO - 0.07132145 + 0.11108862/(Ni + 0.4946589) - 0.044309676/((Ni - 2.063479)*(Ni - 11.0246812847326*Ox))"]
#sym_model_2 = ["((0.391613656210438*NO - 0.008753727*Ni)*(Ni - 2.063479)*(Ni - 11.0247955368982*Ox) - 0.044309676)/((Ni - 2.063479)*(Ni - 11.0247955368982*Ox))"]

#sym_model_1 = ["NO*(0.008724135*NO + 0.33436745)"]
#sym_model_2 = ["(NO*(0.3936062*Ni - 0.6401170034208) - 0.007797495*Ni*(Ni - 1.633584))/(Ni - 1.633584)"]

#sym_model_1 = ["2.0*(NO - 0.094967976)*(0.17264669*Ox + 0.1659710558808)/(Ox + 0.66418284)"]
#sym_model_2 = ["0.40076485*NO - 0.0857823415190645 + 0.003431597119907/(Ox - 0.1786694) + 0.13287898432003/(Ni + Ox)"]

#sym_model_1 = ["(NO*(Ni - 0.9416019) - 0.136217595256531*Ni + 0.128802745846215)/(2.504833*Ni - 2.3684852729827)"]
#sym_model_2 = ["1.6881466*NO/(4.3560247 - 0.490635/(Ox*(Ni - Ox) + 1.9291712)) - 0.04632793"]

#sym_model_1 = ["(NO*(0.3998371*Ni - 0.378123133442924) - 0.05313302*Ni + 0.0503980743070488)/(Ni - 0.94852644)"]
#sym_model_2 = ["0.39498585*NO - 0.05848606 + 0.017632363/(Ni - Ox + 0.39409035) + 0.023485154/(Ni - 0.9395535)"]

#sym_model_1 = ["NO*(NO*(0.0060127177 - 0.0010087828/(Ni - 2.0607255)) + 0.3673369) - 0.040185586"]
#sym_model_2 = ["((0.40113246*NO - 0.06352274)*(Ni - 0.9336623) + 0.0301446952138908)/(Ni - 0.9336623)"]

#sym_model_1 = ["(0.006817127*NO + 0.36064246)*(NO - 0.08828286)"]
#sym_model_2 = ["(NO*(0.0059606577*NO + 0.3542395)*(Ni - 0.13614194) - 0.039245725)/(Ni - 0.13614194)"]

sym_model_1 = ["NO*(0.0060816477*NO + 0.0120636687976019*Ni/(Ni + Ox - 1.2943822) + 0.35524064) - 0.033893026"]
sym_model_2 = ["NO*(0.008215806*NO + 0.34524855)"]
# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)