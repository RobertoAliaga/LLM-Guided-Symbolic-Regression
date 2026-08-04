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
    equation = equation.replace("A", "z[0]").replace("B", "z[1]")

    def nest(t, z):
        # Nested function to evaluate the ODE system.
        dAdt = (-1) * eval(equation)
        dBdt = (1) * eval(equation)
        dzdt = [dAdt, dBdt]
        return dzdt

    # Solve the ODE system using scipy's solve_ivp.
    sol = solve_ivp(nest, t, z0, method="BDF", t_eval=t_eval_d)  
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
number_parameters = 2
lower_bound = np.array([0.1, 0.1])
upper_bound = np.array([10, 10])
to_opt = MBDoE
timesteps = 15
time = np.linspace(0, 10, timesteps)

# Define symbolic models. 

# Run 17 without LLM
#sym_model_1 = ["(1.5014546223045193*A - 0.8002787893918462*B + 0.22304014526106622)/(A + 1.3562915114116956)"]
#sym_model_2 = ["(1.8129675876389901*A - 0.605254156138591*B - 0.26268754121273563)/(A + B + 0.7864911551097817)"]

# Run 18 withouth LLM
#sym_model_1 = ["1.270341972631794*A*(A - 0.46275992033948893*B)/(A**1.9783680859988153 + B)"]
#sym_model_2 = ["(0.22652011188596446*A - 0.11027636868913883*B)*(B + 4.943967052814847)/(A + B)"]

# Run 19 without LLM
#sym_model_1 = ["(1.514972163506869*A - 0.7797693659069556*B + 0.21280066746534207)/(A + 1.5827394357288105)"]
#sym_model_2 = ["A*((A + 5.448791737565581)/(A + 2.594974411304695 + B/A) - 1.0943524539922598)"]

#sym_model_1 = ["(2.676195220894687*A - 1.1462915643611082*B)/(1.7552053228897333*A + B)"]
#sym_model_2 = ["-0.99793154 + 5.0508704/(B/(A - 0.9838648 + 0.8190936/(A + 0.37306702)) + 2.068912)"]

#sym_model_1 = ["(1.0327506*A + B*(0.254905276794483*A - 0.111864673443144*B - 1.7975747769759) + 1.377472079114*B)/(A + 1.33378966723815*B)"]
#sym_model_2 = ["(1.0458179*A + B*(0.272701277091357*A - 0.0788632525311366*B - 2.11544352108274) + 1.33734366738651*B + 0.420058201594941)/(A + 1.2787538513029*B + 0.40165520364008)"]

# Run 20 without LLM
#sym_model_1 = ["A*(A - 0.5269157334057196)/(0.695371724438059*A**2.019918319310328 + B**1.9625027930355425)"]
#sym_model_2 = ["1.4965678067885388*A*(A - 0.5446711935691861)/(A**1.9931994981605787 + B*(0.48591569505534105*A + B))"]

#sym_model_1 = ["(1.5678438960860446*A - 0.8191137735567157*B + 0.12060885303725202)/(A + 1.6086439977338816)"]
#sym_model_2 = ["0.696521432661004*A*(1.8820636*A - B + 0.24925366)/(A**2.0 + 1.1545916)"]

#sym_model_1 = ["(-0.19963315*B**2.0 + (A - 0.030076656)*(B*(0.5362963 - 0.04223756*A) + 0.029632807))/B"]
#sym_model_2 = ["(A*(B*(0.53688216 - 0.042067148*A) + 0.027411232) - 0.20331025*B**2.0)/B"]

# Run 23 with LLM
#sym_model_1 = ["2.741945726365*(A + 0.48992264/(B*(B - 0.36835518) + 0.26219234/B))/(A + B + 2.2127976) - 0.60090012045916"]
#sym_model_2 = ["2.80843622788371*(A + 0.7760309/(B**2.0 + 0.29415816/B))/(A + B + 2.467053) - 0.611291334704824"]

# Run 24 with LLM
#sym_model_1 = ["(5.752836485090118*A - 2.603957344354845*B)/(1 + 3.387556245600224*(A**1.006014823342626) + 5.042790917777205*(B**0.42550013494317035))"] #LLM
#sym_model_2 = ["1.2517045815624261 * (A - 1.2055089651831674*B + 0.7719196488954373*(B**0.9441246219617476))/(0.8497191892288849*A + 1.003825847737462)"] #LLM

#sym_model_1 = ["(1.1692278613864966*A - 0.4955282082788667*B)/(1 + 0.6978737701408946*(A**0.9985301425238181) + 0.31343148799953047*(B**1.0101464186901707))"] #LLM
#sym_model_2 = ["(1.5310890064343432*A-0.6591072096374412*B)/(A+0.580083736876701*B)"] #LLM

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)