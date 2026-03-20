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

#sym_model_1 = ['(T*(0.25558963*H + 0.08973945)/(B + T))']
#sym_model_2 = ['(0.26198348*T*(H*M + 0.19905972)/(M*(B + T)))']

#sym_model_1 = ['(0.3183767*H*T/(1.39611670139507*B + T))']
#sym_model_2 = ['((-0.42224386*H*T/(1.37398357160819*B + T + 1.5477848))/-1)']

#Only ADoK-S with 1000 iterations in second SR (derivative AIC, var per species) + parameter optimization
#sym_model_1 = ['((H * (((1.2794212152578883 - (T * 0.11645878875017757)) - (M * 0.16385940952329955)) * T))/8.958337327412629)']
#sym_model_2 = ['((((0.6193320264011682 - (B * 0.046560862833089224)) * T) * H)/8.998834451655831)']

#sym_model_1 = ['0.38532442*T*(H + 0.1904724/(B + 0.48047718))/(B + T + 2.8840928 - 5.421668/(M + 1.4324414)) - 0.018897923']
#sym_model_2 = ['0.3875181*T*(H + 0.24750528/M)/(B + T + 2.7866294 - 5.397698/(M + 1.5701442)) - 0.023182685']

#sym_model_1 = ['H*T*(-0.01065261178895253*B - 0.006596088347447014*T + 0.09957318662182531)']
#sym_model_2 = ['H*T*(-T*(0.002838226783414844*B + 0.000983258063591911*T - 0.008087540787192692) + 0.05783219689823526)']

#sym_model_1 = ['H*T/(6.938680194806129*B - 0.6025660598980922*(B - T)*(0.4725451508312171*M + T))']
#sym_model_2 = ['-(H + 0.047416218*M)*(T*(0.76038367*B - T) - 0.06329794)*(0.009183615*B + 0.006589724983926*T - 0.09339296)/(0.76038367*B - T)']     
 
#sym_model_1 = ['0.3489508103797071*H*T/(1.5035994118975817*B + T)']
#sym_model_2 = ['H*T*(0.0033239631428678912*B + 0.013934202989688014*T + 0.27361124345904164)/(1.3451721150394644*B + T)']

#sym_model_1 = ['0.3584581885536509*H*T/(1.582810860173259*B + T)']
#sym_model_2 = ['0.31050766*H*T*(5.856916*B - M + 0.39544106)/((1.2769805*B + T)*(5.856916*B - M + 0.39544106) + 0.08362329)']

#sym_model_1 = ['0.23548916673844486*H*T/(B + 0.6891176872341682*T)']
#sym_model_2 = ['H*T*(0.0012441328223055485*B + 0.0031093900893793425*T + 0.207081899111241)/(B + 0.6048525926814412*T)']

#sym_model_1 = ['0.23167804727850905*H*T/(B + 0.665793752721491*T)']
#sym_model_2 = ['T*(H*(0.005694592814116024 + 0.17853352169736728/(B + 0.5422371512880761*T)) - -0.005733979895907606)']


########### NEW VALIDATION ############
#sym_model_1 = ['0.46986902*H*T*(M + T - 3.459196)/((B + 7.215212)*(M + T - 3.459196) - 2.1094072)']
#sym_model_2 = ['H*(0.50537866*T/(B + 7.820398 - 2.5543196/(M + T - 3.4179628)) - 0.003199982)']

#sym_model_1 = ['0.28113421789002846*H*T/(B + T)']
#sym_model_2 = ['0.32308268426481696*H*T/(B + H*(0.13605724757197973*(B - M)*(T - 1.6993688492535244) + 0.15959661573518302) + T)']

#sym_model_1 = ['0.2792712152633074*H*T/(B + T)']
#sym_model_2 = ['H*T/(4.478214837259772*B + 2.0619453014607507*T - -1.9032737706903378)']

#sym_model_1 = ['0.22425669627369893*H*T/(B + 0.552897716826698*T)']
#sym_model_2 = ['0.295053902352316*M*T*(H + 0.13321083935345934)/(B + M*(B + T) - 0.7642046910106439)']

#sym_model_1 = ['0.2135492821112701*H*T/(B + 0.45828879185129695*T)']
#sym_model_2 = ['0.16867355890531446*H*T*(M + 1.9749585477907774)/(B*(M + 1.8395114522092226) + T)']

#sym_model_1 = ['0.41458311354517857*H*T/(1.8714400509020885*B + T)']
#sym_model_2 = ['0.18470776251798562*T*(H + 0.365992233773573)/(B + 0.48442103748201437*T)']

#sym_model_1 = ['0.2909215965276134*H*T/(B + T) - 0.05006628090953451/(B - H + T + 5.150601555107738)']
#sym_model_2 = ['H*T*(M + 1.3600302811696674)/(B*H + 3.8454817730714788*(B + T)*(M + 0.5186587580076211))']


## Less Noise 0.1
#sym_model_1 = ['H*T*(-0.03155138*B - 0.023225075*T + 0.19207865)']  
#sym_model_2 = ['(-H*(T - 0.2575534)*(T*(T - 0.812955) + 0.005870852)*(0.03146263*B + 0.022848839*T - 0.19026464) + 0.002814137*T - 0.002287766744835)/((T - 0.812955)*(T - 0.2575534))']

#sym_model_1 = ['H*T/(4.54751292403933*B + 2.7202664868461968*T)']
#sym_model_2 = ['-H*T*(0.007010565887069699*B + -0.014964466646522633*T - 0.29116212014619414)/(1.2431819209777513*B + T)']

#sym_model_1 = ['0.33100438488502726*H*T*(T + 10.088155127770323)/(17.092202632508418*B + T*(T + 10.085370948208904))']
#sym_model_2 = ['T*(0.32461703*H - 0.027423242)*(T + 8.902153)/(15.160207*B + T*(T + 8.902153))']

#sym_model_1 = ['0.358793232211827*H*T/(1.56516420122277*B + T)']
#sym_model_2 = ['0.37888674437332087*H*T/(1.5510442997038425*B + T + 0.3651168529980852)']

#sym_model_1 = ['0.3759196348946098*H*T/(1.543903096779198*B + 0.08288081510539021*H + T)']
#sym_model_2 = ['0.3700294369028434*H*T/(1.4811706667054625*B + T + 0.33889048829882534)']

#sym_model_1 = ['H*T*(H*(0.000155840066920698*H*M - 0.0015258907227946724) + 0.206006812947658)/(B + 0.5034935154583225*T)']
#sym_model_2 = ['0.37325880940482*H*M*T/(B*(1.5819185511545197*M + 0.296046724590317) + M*T)']

# Less Noise 0.15
#sym_model_1 = ['0.2898968070515926*H*T/(B + T)']
#sym_model_2 = ['1.0793374324013854*H*T/(B + T - -13.662550509245694)']

#sym_model_1 = ['0.28866069603695665*H*T/(B + T)']
#sym_model_2 = ['T*(0.047814423219644415*H + 0.13396697362932264/(B + T + 7.751884506718159/(H - 10.803159607449464)))']

#sym_model_1 = ['(0.2935311967042289*H*T - 0.028263685934109373)/(B + T)']
#sym_model_2 = ['0.2879734506224574*H*T/(B + T)']

#sym_model_1 = ['T*(0.408330092847189*H*M - 0.119173818555672)/(M*(1.8311030217641409*B + T))']
#sym_model_2 = ['0.34593351075244494*H*T/(1.5120216647913567*B + T)']

#sym_model_1 = ['0.3523891431228901*H*T/(1.5597863424331544*B + T)']
#sym_model_2 = ['H*T/(4.284018854817956*B - -0.17756628251708031*H + 2.6622868699671396*T)']

#sym_model_1 = ['H*T*(0.0031070573658324523*T*(B + T) + 0.2451665052956185)/(B + T)']
#sym_model_2 = ['H*T*((0.05199789079418826 - 0.00950965680327399*B)*(B + T) + 0.1409165688279586)/(B + T)']

#sym_model_1 = ['H*T*(0.0031070573658324523*T*(B + T) + 0.2451665052956185)/(B + T)']
#sym_model_2 = ['H*T*((0.05199789079418826 - 0.00950965680327399*B)*(B + T) + 0.1409165688279586)/(B + T)']

# Noise 0.1

#sym_model_1 = ['0.21750691377372433*H*T/(B + 0.5818801189730428*T)']
#sym_model_2 = ['(-0.05925813964377331*B + 0.29187402497444564*H*T - -0.06295562040392313*T)/(B + T)']

#sym_model_1 = ['0.23311937632764557*H*T/(B + 0.6445879876306408*T)']
#sym_model_2 = ['0.2819238052997629*H*T/(B + T)']

#sym_model_1 = ['0.33037445*T*((H + 0.13440296)*(T - 1.1545528) - 0.003264489)/((T - 1.1545528)*(1.37040129982015*B + T + 0.159404339178378))']
#sym_model_2 = ['0.3620398825670823*H*T/(1.5704660575498173*B + T)']

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)