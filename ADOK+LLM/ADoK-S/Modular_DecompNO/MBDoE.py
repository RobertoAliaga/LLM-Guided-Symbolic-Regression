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
    equation = equation.replace("T", "z[0]").replace("H", "z[1]").replace("B", "z[2]").replace("M", "z[3]")

    def nest(t, z):
        # Nested function to evaluate the ODE system.
        dTdt = (-1) * eval(equation)
        dHdt = (-1) * eval(equation)
        dBdt = eval(equation)
        dMdt = eval(equation)
        dzdt = [dTdt, dHdt, dBdt, dMdt]
        return dzdt

    # Solve the ODE system using scipy's solve_ivp.
    sol = solve_ivp(nest, t, z0, method="RK45", t_eval=t_eval_d)  
    return sol.y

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
number_parameters = 4
lower_bound = np.array([1, 3, 0, 0.5])
upper_bound = np.array([5, 8, 2, 3])
to_opt = MBDoE
timesteps = 15
time = np.linspace(0, 10, timesteps)

# Define symbolic models. 

# Experiment 1
#sym_model_1 = ["0.43869712233600283 * (H * T) / ((B*1.9562983115159094) + (T*1.2585639994900861))"]
#sym_model_2 = ["0.2795405387844373*H*T/(B + T)"]

# Experiment 2
#sym_model_1 = ["0.782865661288668 * (H * T) / (B*3.281945783635592 + T*1.9909233816258336 + H*0.19690593954158067)"]
#sym_model_2 = ["H*T/(4.341196267408476*B + 2.9051045336434638*T)"]

# Experiment 3
#sym_model_1 = ["0.3487935154056104*H*T/(1.5505860751136367*B + T)"]
#sym_model_2 = ["0.6029966256835982 * (H * T) / (1 + 2.293103772940887*B + 10*T/H)"]

# Experiment 4
#sym_model_1 = ["(0.6926594069491844 * T * H)/((1 + 10*B)*(1 + -0.1495334422883139*M))"]
#sym_model_2 = ["(T*(B - 0.4140963)*(2.0*B - M) + 0.00038369035)*(0.057233393*H - 0.085140738827158*M - 0.057233393*T + 0.401448093790577)/((B - 0.4140963)*(2.0*B - M))"]

#sym_model_1 = ["-0.059946578*T*(B - H + T - 4.951004) - 0.0180306885693038/(B - H + 6.2138553) + 0.0336544824671662/M"]
#sym_model_2 = ["-(T*(B - 1.8630866) - 0.014203989)*(0.06030696*B - 0.06030696*H + 0.06030696*T - 0.30173308928448)/(B - 1.8630866)"]

#sym_model_1 = ["0.2264625746872819*H*T/(B + 0.6071278205779681*T)"]
#sym_model_2 = ["(0.71749586*T - 5.00218584694846)*(0.029586863*B*(B + 0.9712208) - H*T)/((B + 0.9712208)*(T + 12.972089))"]

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)