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

##### 200 iterations in second SR
# Iteration 1:
# sym_model_1 = ['H*T*(0.022237526*B + 0.022237526*T + 0.15859906)/(B + T)']
# sym_model_2 = ['H*T*(0.025222769662488*B + 0.017844902*T + 0.19759034)/(1.413444*B + T)']

# Iteration 2:
# sym_model_1 = ['(0.24102379194055*H*T/(B - 0.38772833*H + T + 1.7980106))']
# sym_model_2 = ['(0.32542196*H*T/(B + T + 0.5865268))']

# Iteration 3:
# sym_model_1 = ['(0.3332061*H*T/(B + T + 0.60554236))']
# sym_model_2 = ['(0.32967564*H*T**2/((B + T)*(T + 0.48257422)))']

##### 1000 iterations in second SR (derivative AIC)

# Iteration 1:
# sym_model_1 = ['((-T*((B + T)*(0.054556273*H - 0.113389812359473) + 0.5618461)/(B + T))/-1)']
# sym_model_2 = ['(H*T/(T + 12.48595))']

# Iteration 2:
# sym_model_1 = ['H*T*(0.020884851*B + 0.020884851*T + 0.16395774)/(B + T)']
# sym_model_2 = ['((H*T*(0.03317134*T - 0.36185017)/(B + 2.6287105))/-1)']

### 1000 iterations in second SR (concentration AIC)
# sym_model_1 = ['((-T*((B + T)*(0.054556273*H - 0.113389812359473) + 0.5618461)/(B + T))/-1)']
# sym_model_2 = ['((-0.30065653*H*(T + 0.6887753)/(-B/(T*(0.044086978*H - 0.53681517) - 0.15934782) + T + 1.1238686) + 0.03914476)/-1)']

# sym_model_1 = ['((-H*(T + 0.049115647)*(0.04579533*B**2*M + 0.047977768*M + 0.04579533*T)/(B**2*M + T))/-1)']
# sym_model_2 = ['((-T*((B + T)*(0.054159876*H - 0.0960735) + 0.4817172)/(B + T))/-1)']

# sym_model_1 = ['((-0.35107118*H*T/(B + 0.27747723*H + T))/-1)']
# sym_model_2 = ['((-0.38917252*H*T/(1.4403348*B + 0.3022255*H + T))/-1)']

# sym_model_1 = ['((-H*T/(3.5855763*B + 0.77482194*H + 2.47746455779085*T))/-1)']
# sym_model_2 = ['(0.27528328*H*T/(B + T))']

# sym_model_1 = ['(0.27750686*H*T/(B + T))']
# sym_model_2 = ['((-H*T*(M + T)/(1.1600544*H + (3.87730085459998*B + 3.15914762153462*T)*(M + T)))/-1)']

####### Official Tests #######
# Only ADoK-S with 1000 iterations in second SR (concentration AIC)
# sym_model_1 = ['((-H*(M*(0.02110938*M + 0.012755153*T - 0.19711727) + 0.446038))/-1)']
# sym_model_2 = ['((H*T*(0.006897476*B - 0.07417089))/-1)']

# sym_model_1 = ['((-0.27107382*H*T/(M + 0.745493343639033*T))/-1)']
# sym_model_2 = ['((-H*T*(0.009618053*M + 0.00632003334393895*T + 0.20444693)/(M + 0.657101114325212*T))/-1)']

# sym_model_1 = ['(H*(0.29628885*T/(B + T - 0.029899422/(B - 1.686274)) - 0.0074663125))']
# sym_model_2 = ['(-0.29117477*H*(B - 1.695273)*(0.025327515*M - T)/((B - 1.695273)*(B + T) - 0.011683654))']

# sym_model_1 = ['(0.30906963*H*(T/(B + T + 0.02402217/(T - 1.3197647)) - 0.036923412) + 0.0067517683)']
# sym_model_2 = ['((-0.32053083*H*T/(1.41809446562542*B + T))/-1)']

# sym_model_1 = ['((H - 0.02180664*M + 0.02180664*T**2)*(0.28550246*T*(B - 1.7083958) - 0.0063598054*(B - 1.7083958)*(B + T) - 0.00010061371137935)/((B - 1.7083958)*(B + T) + 0.01582025))']
# sym_model_2 = ['((-1.388358*H*T/((B + 2.2688434)*(T + 3.0715117)))/-1)']

#Only ADoK-S with 1000 iterations in second SR (concentration AIC) -> AIC with variance per species
#sym_model_1 = ['((H*T*(0.006009574*B - 0.071284994))/-1)']
#sym_model_2 = ['(0.054267995*T*((H + 0.12030121*T)*(0.811648896928854*B + 2*T - 4.01147526148846) - 0.5719561)/(0.811648896928854*B + 2*T - 4.01147526148846))']   

#sym_model_1 = ['(0.2560835*(T*(B - 2*T + 0.905351) - 0.03407539)*(H + 0.31701386*T - 0.72701834659538)/((B + T)*(B - 2*T + 0.905351)))']
#sym_model_2 = ['((0.28570276*T*(H + 0.21128552)*(T - 1.3051081) + 0.0211219593343584)/((T - 1.3051081)*(B + T + 0.32140106)))']

#sym_model_1 = ['(-0.01726121*H*T*((T - 1.3150954)*(1.1947495536117*B + T - 8.67278) + 0.08657426)/(T - 1.3150954))']
#sym_model_2 = ['(-(0.0153280115*H + (T - 1.3183262)*(1.21440348106329*B + T - 8.524348))*(0.017357731*T*(H + 0.30430615) - 0.0042679175)/(T - 1.3183262))']

#sym_model_1 = ['(-H*(0.00319508000000002*B - 0.266726810087088*T)/(B + 0.83510715*T))']
#sym_model_2 = ['(0.25634113*H*T/(B + 0.80004364*T))']

#sym_model_1 = ['(0.36887679*H*T/(1.93710228868635*B + T))']
#sym_model_2 = ['(-H*(T*(0.024900593*B + 0.024900593*T - 0.183822825984331) + 0.006034243))']

# sym_model_1 = ['(T*(0.25558963*H + 0.08973945)/(B + T))']
# sym_model_2 = ['(0.26198348*T*(H*M + 0.19905972)/(M*(B + T)))']

sym_model_1 = ['(0.3183767*H*T/(1.39611670139507*B + T))']
sym_model_2 = ['((-0.42224386*H*T/(1.37398357160819*B + T + 1.5477848))/-1)']
               
# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)