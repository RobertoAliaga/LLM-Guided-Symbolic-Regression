# Import packages
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
#np.random.seed(1998)

Y_BS = 5
Y_PS = 2

# Symbolic regression (SR) model function to solve ODEs defined by the SR models.
def SR_model(z0, equation, t, t_eval_d):
    # 'z0' is the initial condition, 'equations' are the model equations, 't' is the time interval,
    # and 't_eval' are the time points at which to evaluate the solution.

    # Replace species symbols in equations with corresponding state variables.
    equation = str(equation[0])  # Assuming equation is a list with one string element.
    equation = equation.replace("B", "z[0]").replace("Sub", "z[1]").replace("P", "z[2]")

    def nest(t, z):
        # Nested function to evaluate the ODE system.
        dBdt = eval(equation)
        dSdt = -1/Y_BS * eval(equation)
        dPdt = Y_PS/Y_BS * eval(equation)
        dzdt = [dBdt, dSdt, dPdt]
        return dzdt

    # Solve the ODE system using scipy's solve_ivp.
    sol = solve_ivp(nest, t, z0, method="BDF", t_eval=t_eval_d)  

    if not sol.success:
        return None

    if sol.y.shape[1] != len(t_eval_d):
        return None

    if not np.all(np.isfinite(sol.y)):
        return None
    
    return sol.y

def MBDoE(ic, time, sym_model_1, sym_model_2):
    # Function for Model-Based Design of Experiments (MBDoE).
    # 'ic' is the initial condition, 'time' is the time points, and 'sym_model_1' and 'sym_model_2' are the models.

    # Solve the ODEs for each model.
    SR_thing_1 = SR_model(ic, sym_model_1, [0, np.max(time)], list(time))
    SR_thing_2 = SR_model(ic, sym_model_2, [0, np.max(time)], list(time))

    if SR_thing_1 is None or SR_thing_2 is None:
        return 1e10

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
        res = minimize(to_opt, x0, args=(time, sym_model_1, sym_model_2), method='l-BFGS-B', bounds=bounds)
        localsol[i] = res.x
        localval[i] = res.fun

    # Find the best solution among all starts.
    minindex = np.argmin(localval)
    return localval[minindex], localsol[minindex]

# Setting parameters for the optimization routine.
multistart = 20
number_parameters = 3
lower_bound = np.array([0.1, 2, 0])
upper_bound = np.array([2, 20, 5])
to_opt = MBDoE
timesteps = 15
time = np.linspace(0, 15, timesteps)

# Define symbolic models. 

# Experiment 1 without LLM
#sym_model_1 = ["2.5*B/(B + 5.515694)"]
#sym_model_2 = ["2.5*(0.0005589796*B + 0.0027350662*Sub)*(B + P/(0.73716533*B + 0.225800964799234)) + 1.0416206 - 1.769833875/(B + 1.5034789)"]

#sym_model_1 = ["2.5*B*((B + 0.16608955*Sub)*(0.0024888013*Sub + 0.015032114) + 0.33573812)/(B + 0.16608955*Sub)"]
#sym_model_2 = ["2.5*(0.0037294987*B - 0.013217019)*(Sub + 3.937333) + 0.867641875"]

#sym_model_1 = ["-2.5*B*(B*Sub*(0.00015806723*Sub - 0.0063224933) - 0.39886612)/(B + 1.8959239)"]
#sym_model_2 = ["2.5*B*(0.0030514228*B*Sub + 0.72344303)/(B + 4.4009852)"]

#sym_model_1 = ["2.988326*B*Sub/(Sub*(B + 5.1418858) + 21.22028)"]
#sym_model_2 = ["B*(0.017836131 + 2.4473803/(B + 3.564898 + 23.60767/Sub))"]

#sym_model_1 = ["2.98338*B*Sub/(Sub*(B + 5.1493535) + 21.075102)"]
#sym_model_2 = ["2.55304425*B*(Sub - 0.26659796)/((B + 4.0048847)*(Sub - 0.26659796) + 11.880752)"]

#sym_model_1 = ["B*Sub/(Sub*(0.336468434045626*B + 1.7156386) + 7.0760784)"]
#sym_model_2 = ["2.5*B*(0.015305297 + 1.792937/(B + 9.12295138424822*B/Sub + 12.611567))"]

#sym_model_1 = ["3.0569534*B*Sub/(Sub*(B + 5.138897) + 24.119646)"]
#sym_model_2 = ["5.0*Sub*(0.6058617*B - 0.0178355729233104)/((B + 5.1274557)*(Sub + 1.7585295))"]

# Experiment 2 without LLM
#sym_model_1 = ["0.19950926*B*(P + Sub)/(B + 0.39055777*P + 0.39055777*Sub)"]
#sym_model_2 = ["B*(0.001554755*B + 0.07636842 + 1.2661567/(B + 2.0370455 + 4.3058815/(B*Sub)) - 0.2858645/Sub)"]

#sym_model_1 = ["(B*Sub*(P + 2.0380976)*(2.5*B*(0.0001362063*B + 0.030853007) - 0.0742052875*P + 1.664456575) - 25.6661*B - 0.1629446625*Sub*(P + 2.0380976))/(B*Sub*(P + 2.0380976))"]
#sym_model_2 = ["0.08259641*B - 0.060827545*P + 1.5279834 - 21.2183475/((P + 1.9495968)*(Sub - 0.4245213)) - 0.1487251/B"]

#sym_model_1 = ["2.5*(0.013201868 + 0.021267401/(Sub - 3.611439) + 0.04045991/(B + 2.1076818))*(1.2928947*B - 28.1009861450286 + P/B) + 2.40468175"]
#sym_model_2 = ["2.5*(B - 22.26958)*(0.01730757 + 0.03283704/(Sub - 3.0809276) + 0.041095477/(B + 1.6598487)) + 2.4523395"]

#sym_model_1 = ["((B + 2.974693)*(0.02974014*B + 0.02974014*Sub + 1.4716476) - 5.535784)/(B + 2.974693)"]
#sym_model_2 = ["2.5*B*(0.019153006*B*Sub + 0.59853476*Sub + 0.558633389335268)/(B*Sub + 29.166878)"]

#sym_model_1 = ["2.5*B*Sub/(0.6116134*B*Sub + 2.1339827*B + 5.978143*Sub)"]
#sym_model_2 = ["2.5*Sub/((0.6640991 + 6.505116/B)*(Sub + 1.8667427)) + 0.133268945"]

#sym_model_1 = ["3.248124*B*Sub/(Sub*(B + 6.0707297) + 23.312988)"]
#sym_model_2 = ["3.23665525*Sub*(B*(-B + Sub + 0.058642745) - 0.1294572)/((Sub*(B + 5.5399175) + 28.707275)*(-B + Sub + 0.058642745))"]

#sym_model_1 = ["3.15725125*B*Sub/(Sub*(B + 5.4802957) + 24.677473)"]
#sym_model_2 = ["0.61523035/(0.17168202 + 0.58934236/Sub + 1.2615956/B)"]

# Experiment 3 without LLM
#sym_model_1 = ["0.090314635*(-Sub + (B + Sub)*(B*P + 1.2092993))/(B*P + 1.2092993)"]
#sym_model_2 = ["0.1719265*(B*Sub + P*(B + 4.1944914))/(B + 4.1944914)"]

#sym_model_1 = ["B*(3.686959*Sub - 14.2681186656129)/((B + 9.205112)*(Sub - 3.4215631))"]
#sym_model_2 = ["(2.5*B*Sub*(0.028448263*B + 0.554533613212784) - 2.09942375*B - 2.72603854672012)/(Sub*(B + 1.2984699))"]

# Experiment 4 without LLM
#sym_model_1 = ["2.5*B/(B + 5.5160146)"]
#sym_model_2 = ["(0.0073973325*Sub*(B**2.0 + 1.46109818769764*P) + (B + 1.231647)*(0.00134058385*B**2.0 + 1.0508877) - 1.50158763105465)/(B + 1.231647)"]

#sym_model_1 = ["((-2.5*B*(0.0005168991*P - 0.031244345) + 1.15135805)*(0.198004745777747*B*Sub - B + P + 2.94965650136702) - 3.41030775)/(0.198004745777747*B*Sub - B + P + 2.94965650136702)"]
#sym_model_2 = ["(2.8358464*B + Sub)/(P + P/Sub + 20.844028 + Sub/(B*P)) + 0.18117645"]

#sym_model_1 = ["0.0667033525*B + 1.1975401 - 2.42788675/(Sub + 1.2702113) - 0.503216875/B"]
#sym_model_2 = ["Sub*(0.05022364*B + 1.4487932)/(Sub - 2.3091717/(P + 0.03237834*Sub) + 22.37818/(B - 0.19761941))"]

#sym_model_1 = ["(0.5899725*B*Sub + 2.2317620143455)/(0.19119403*B*Sub + 1.0*Sub + 7.12816102710191)"]
#sym_model_2 = ["B*(0.04931971 + 1.1542687/(B + 1.2999358/(B*P - 0.1723662) + 21.832703/(0.6741986*Sub - 0.678894))) + 0.3122029"]

#sym_model_1 = ["2.5*B*(Sub - 0.42753306)/((0.835993744091614*B + 4.6394191782984)*(Sub - 0.42753306) + 15.013720329328)"]
#sym_model_2 = ["2.98345725*B*Sub/(Sub*(B + 4.8306623) + 24.803232)"]

#sym_model_1 = ["B*(3.5859969*Sub + 0.419637683775799)/((B + 7.1209326)*(Sub + 2.118782))"]
#sym_model_2 = ["2.5*B*Sub/(Sub*(0.787116105765106*B + 3.97299640775952) + 22.9244401597342)"]

#sym_model_1 = ["B*(Sub + 0.33998284)/((B + 7.323604)*(0.2712092*Sub + 0.721564074050128))"]
#sym_model_2 = ["B*Sub/((B + 7.457992)*(0.27726918*Sub + 0.51875526))"]

#sym_model_1 = ["B*(3.6737936*Sub + 0.675316828579201)/((B + 7.5312786)*(Sub + 2.211722))"]
#sym_model_2 = ["3.0853325*B*Sub/(B*Sub + 5.1834803*Sub + 22.900171)"]

#sym_model_1 = ["3.0774515*B*Sub/(Sub*(B + 5.1995034) + 22.334856)"]
#sym_model_2 = ["3.1741009*B/(B + 6.529371 + 32.550617/Sub) + 0.12704779"]

# Exp 1 with LLM
#sym_model_1 = ["2.3263505845776216*B/(B+5.263645320264576)"] #LLM
#sym_model_2 = ["5.283102587174243*B*Sub/((B+6.918702631438821)*(Sub+8.147607183186514+-0.4281826791832286*P))"] #LLM

#sym_model_1 = ["2.5*Sub*(B + P)*(0.031714268*B - 0.031714268*P + 0.5985877)/(0.8297948*Sub*(B + P) + 40.192745)"]
#sym_model_2 = ["1.0744499752779977*(B**1.1539119754274556)*(Sub**0.9346446589288513)/((0.8117547657964315+Sub)*(0.9301710755735432+B)) * (1--0.06747239876796018*P)"] #LLM

sym_model_1 = ["0.0187844435*Sub + 4.0574335 - 0.264173025/(B + P) - 86.417485/(B + 23.170378)"]
sym_model_2 = ["0.32260045 + 2.5*(1.7756203*B + 0.299965427484071*Sub - 4.1231554692879/(B*P + 0.84438324))/(B + 30.028809)"]

# Exp 2 with LLM
#sym_model_1 = ["4.559833689016377*B*Sub/((B+6.23941550146777)*(Sub+7.268590235526593+-0.488234771629087*P))"] #LLM
#sym_model_2 = ["2.5*B*(0.03220931*B - 0.03220931*P + 0.032312423*Sub + 0.057661680087718)/(B - P + 1.7902178)"]

#sym_model_1 = ["(-8.838334*Sub + (Sub - 3.7821946)*(0.054786285*B - 0.023105605*P + 1.769314)*(B + P + 6.48388) + 20.8006641277964)/((Sub - 3.7821946)*(B + P + 6.48388))"]
#sym_model_2 = ["(-7.4662835*Sub + (Sub - 3.8237817)*(0.05201939*B - 0.015797395*P + 1.72014875)*(B + 0.77371633*P + 5.565631) + 18.095607214312)/((Sub - 3.8237817)*(B + 0.77371633*P + 5.565631))"]

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)