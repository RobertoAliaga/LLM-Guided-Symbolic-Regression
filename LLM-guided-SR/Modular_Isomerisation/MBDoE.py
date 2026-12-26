# Import packages
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from time import perf_counter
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

# ===== Theoretical isomerisation -- ADoK-S =====
 
# Run 041 -- 2 iterations  (old run 17)
#sym_model_1 = ["(1.5014546223045193*A - 0.8002787893918462*B + 0.22304014526106622)/(A + 1.3562915114116956)"]
#sym_model_2 = ["(1.8129675876389901*A - 0.605254156138591*B - 0.26268754121273563)/(A + B + 0.7864911551097817)"]
 
# Run 042 -- 2 iterations  (old run 18)
#sym_model_1 = ["1.270341972631794*A*(A - 0.46275992033948893*B)/(A**1.9783680859988153 + B)"]
#sym_model_2 = ["(0.22652011188596446*A - 0.11027636868913883*B)*(B + 4.943967052814847)/(A + B)"]
 
# Run 043 -- 2 iterations  (new run 1)
#sym_model_1 = ["-0.78896594 + 3.3139162/(1.275432 + (B + 1.2903306)/A) + 0.14483044/A"]
#sym_model_2 = ["-0.74984676 + 0.07772752/(A - 0.19413185) + 3.2043247/(1.2639105 + (B + 1.1636595)/A)"]
 
# Run 044 -- 3 iterations  (new run 6)
#sym_model_1 = ["A*(0.041012315682980464 + 1.8208330234258612/(A + B)) - 0.5947304196812375"]
#sym_model_2 = ["(A - 0.42714117636409543)*(B*(0.016719851160903118 - 2.570860716068568/(A + B)) + 1.7780606476074294)/A"] # First model didn't run
#sym_model_1 = ["(-2.61806*B + (0.0966376*A + 1.2474867)*(0.16277584*A*B + B + 1.2738134))/(0.16277584*A*B + B + 1.2738134)"]
#sym_model_2 = ["(-3.1604166*B + (0.07984451*A + 1.8180853)*(0.12770763*A*B + B + 1.2187713) - 0.6589018)/(0.12770763*A*B + B + 1.2187713)"]
 
# Run 045 -- 4 iterations  (old run 19)
#sym_model_1 = ["(1.514972163506869*A - 0.7797693659069556*B + 0.21280066746534207)/(A + 1.5827394357288105)"]
#sym_model_2 = ["A*((A + 5.448791737565581)/(A + 2.594974411304695 + B/A) - 1.0943524539922598)"]
#sym_model_1 = ["(2.676195220894687*A - 1.1462915643611082*B)/(1.7552053228897333*A + B)"]
#sym_model_2 = ["-0.99793154 + 5.0508704/(B/(A - 0.9838648 + 0.8190936/(A + 0.37306702)) + 2.068912)"]
#sym_model_1 = ["(1.0327506*A + B*(0.254905276794483*A - 0.111864673443144*B - 1.7975747769759) + 1.377472079114*B)/(A + 1.33378966723815*B)"]
#sym_model_2 = ["(1.0458179*A + B*(0.272701277091357*A - 0.0788632525311366*B - 2.11544352108274) + 1.33734366738651*B + 0.420058201594941)/(A + 1.2787538513029*B + 0.40165520364008)"]
 
# Run 046 -- 4 iterations  (old run 20)
#sym_model_1 = ["A*(A - 0.5269157334057196)/(0.695371724438059*A**2.019918319310328 + B**1.9625027930355425)"]
#sym_model_2 = ["1.4965678067885388*A*(A - 0.5446711935691861)/(A**1.9931994981605787 + B*(0.48591569505534105*A + B))"]
#sym_model_1 = ["(1.5678438960860446*A - 0.8191137735567157*B + 0.12060885303725202)/(A + 1.6086439977338816)"]
#sym_model_2 = ["0.696521432661004*A*(1.8820636*A - B + 0.24925366)/(A**2.0 + 1.1545916)"]
#sym_model_1 = ["(-0.19963315*B**2.0 + (A - 0.030076656)*(B*(0.5362963 - 0.04223756*A) + 0.029632807))/B"]
#sym_model_2 = ["(A*(B*(0.53688216 - 0.042067148*A) + 0.027411232) - 0.20331025*B**2.0)/B"]
 
# Run 047 -- 4 iterations  (new run 4)
#sym_model_1 = ["((0.19374119*A - 0.5231762)*(A + B**3.0) + 1.3150095)/(A + B**3.0)"]
#sym_model_2 = ["0.16751214571153708*A/(B/(A + (1.4719687850958005 - B/A)/B) + (A - 1.1921013464083576)/(A - 0.4058533117705832))"]
#sym_model_1 = ["0.14244898661955635*A - 0.37259017445400805/(A/(B - 1.3054224471384988) + 0.30730819556906835)"]
#sym_model_2 = ["0.14578088*A - 0.34741965/((A - 0.148414)/(B - 1.2865925) + 0.26085386)"]
#sym_model_1 = ["-(2.3100052103285758*A - B)*(0.041280333252848925*B - 1.0723054325587136)/(A + 5.480458321036359)"]
#sym_model_2 = ["(2.2470027080842656*A - B)/(A + 0.48409903646879465*B + 4.4363476445315495)"]
 
# Run 048 -- 5 iterations  (new run 3)
#sym_model_1 = ["A/(0.38524592979930783*A + B) - 0.15277867322186028 - 0.280370441753362/(B + 0.12626015343536934)"]
#sym_model_2 = ["(A - 0.27355525)/(0.372502269842581*A + B + 0.11525102/(B + 0.027366439)) - 0.17411871"]
#sym_model_1 = ["-A*(0.044284895*B/(A - 0.05640354) - 0.16234523 + 0.059006892/(A - 2.0546756))"]
#sym_model_2 = ["-A*(0.043858636*B/(A - 0.05640354) - 0.16234523 + 0.06101215/(A - 2.0546756)) - 0.012837713"]
#sym_model_1 = ["A*(3.3368177523758*A - 1.3591742*B)/((9.290249*A - B)*(0.13616312*A + 0.13616312*B + 0.7945365))"]
#sym_model_2 = ["-A*((B/(9.271347*A - B) - 0.57673025)/(0.15234545*A + 0.15234545*B + 0.9053372) + 0.06308225) - 0.07623646"]
#sym_model_1 = ["1.1977009*A/(0.50861996*A + A/(A - 0.30261838*B) + B) - 0.0084125529101262*B - 0.120946094"]
#sym_model_2 = ["(1.9565184857707818*A - B)/(A + 3.3183814115977954)"]
 
# Run 049 -- 6 iterations  (new run 2)
#sym_model_1 = ["-0.340103062272761 + 0.9705606940991647/(-0.0872515214271039*B + 0.5635277758513381 + B/A)"]
#sym_model_2 = ["(1.911164541674184*A - B + 0.37419717650120987)/(1.1747660127974033*A + 2.5496895400785258)"]
#sym_model_1 = ["(-1.4793903402332773*A + 0.6261902231653419*B)/((A + B)*(0.045510003761568774*B - 0.9992749374041013))"]
#sym_model_2 = ["(2.7193656068728513*A - 1.146704530098679*B)/(1.7908139494283193*A + B)"] # First models didn't run
#sym_model_1 = ["A*(3.3008553700990166*A - 1.373867275616567*B)/(A*(2.2550451763785735*A + B) + 1.1153582959331578)"]
#sym_model_2 = ["-1.3884894089152*B/(A + (0.4849959 + 1.5131463/(2.0*A + B))*(B + 0.27255675) - 1.1326257) + 1.56451043286643"]
#sym_model_1 = ["-(2.4794753051518352*A - B)*(0.02616661048708094*B - 0.7893988986551916)/(A + 3.424188873945158)"]
#sym_model_2 = ["(2.4490088187774717*A - B)/(1.5226348337728757*A + B + 0.17177236158251485)"] # First model didn´t run
#sym_model_1 = ["(2.3718398*A - B)*(3.5163138*A + B - 1.0056192)/((1.2655797*A + 0.89870733*B + 1.4110726)*(3.5163138*A + B - 1.0056192) - 0.6847826)"]
#sym_model_2 = ["(-1.60372461835163*(-A + 0.41832674*B)*(2.0*B - 0.9803858) - 0.000754358131159627)/((2.0*B - 0.9803858)*(A + 0.30140302*B + 1.9037654))"] # New IC already existed with first model
 
# Run 050 -- 8 iterations  (new run 5)
#sym_model_1 = ["((0.19376831*A - 0.52331877)*(A + B**3.0) + 1.3153349)/(A + B**3.0)"]
#sym_model_2 = ["0.24749783*A - 1.179215 + 1.8906505/(A - (B*(0.48300466 - B/A) - 0.3955899)/A) + 0.3991208/A"]
#sym_model_1 = ["(((A - B)*(B - 0.74496335) - 0.09730507)*(-A*(0.014939044*A - 0.31057912) - 0.09935813*B - 0.121202352698142) - 0.045844786)/((A - B)*(B - 0.74496335) - 0.09730507)"]
#sym_model_2 = ["A - (0.019721726636413736*A + 0.6554055802635266)*(A + 0.17112673001157713*B)"]
#sym_model_1 = ["-A*(0.014887008610906409*A - 0.29272948362264645) - 0.11163726680847437*B + 0.026643091021138543"]
#sym_model_2 = ["-A*(0.015454322494562179*A - 0.29981693431642564) - 0.11011403859495063*B"]
#sym_model_1 = ["-A*(0.012305878151398851*A - 0.2737215100450616) - 0.10350622471959998*B"]
#sym_model_2 = ["-A - (0.01857881165826808*A - 1.321029421320468)*(A - 0.09032496797547458*B)"]
#sym_model_1 = ["2.753946*(A - 0.43118724*B)*(B + 0.29516545)/((1.7061204*A + B)*(B + 0.29516545) + 2.4929044)"]
#sym_model_2 = ["(1.8250785*A - 0.78967492887843*B)/(A + 0.0366678*B**2.0 + 3.3148153)"]
#sym_model_1 = ["-(0.01621345 + 4.2517967/(3.001745*A + B + 11.219255))*(B + 5.518269) + 2.16084"]
#sym_model_2 = ["(2.1874885861410682*A - B - -0.15139185482844958)/(A + 0.5813632207189068*B + 3.468216645330661)"]
#sym_model_1 = ["(0.09876112*A + B)*(1.7689076*A - 0.7689076*B)/((0.09876112*A + B)*(A + 0.5571492*B + 1.1509372) + 0.9606122)"]
#sym_model_2 = ["(2.0*A - 0.874161*B)*(B + 0.011950951)/((B + 0.011950951)*(A + 0.5260685*B + 2.661967) + 0.19306412)"] # IC already existed with first model
 
# ===== Theoretical isomerisation -- DASyR-LLM =====
 
# Run 051 -- 1 iteration  (old run 21)
    # no MBDoE step
 
# Run 052 -- 1 iteration  (old run 22)
    # no MBDoE step
 
# Run 053 -- 1 iteration  (new run 1)
# It 1 eval time: 417.67
# Equation:  (k1*A - k2*B)/(1 + k3*(A**k4) + k5*(B**k6))
# Params:    [9.49770884935294, 4.4750772696762, 9.574096984656924, 0.8299305461403262, 1.27488213433673, 1.0592490235957799]
 
# Run 054 -- 1 iteration  (new run 2)
# It 1 eval time: 363.74
# Equation:  k1*(A**k2)*(k3-B/A)/(1+(A**k4)+k5*(B**k6))
# Params:    [0.7366022526864512, 0.9902789640043498, 2.3949695601513974, 0.9829009927974882, 1.1529322195602283, 0.63702989266355]
 
# Run 055 -- 1 iteration  (new run 6)
# It 1 eval time: 276.38
# Equation:  (k1*A-k2*B)/(1+k3*A+k4*B)
# Params:    [1.1412564965018457, 0.5145527560236517, 0.67101200574791, 0.2535381822925725]
 
# Run 056 -- 2 iterations  (old run 23)
#sym_model_1 = ["2.741945726365*(A + 0.48992264/(B*(B - 0.36835518) + 0.26219234/B))/(A + B + 2.2127976) - 0.60090012045916"]
#sym_model_2 = ["2.80843622788371*(A + 0.7760309/(B**2.0 + 0.29415816/B))/(A + B + 2.467053) - 0.611291334704824"]
 
# Run 057 -- 2 iterations  (new run 4)
#sym_model_1 = ["0.1522697*A - 0.19733225/(A/(B**2.0 - 1.597027) + 0.4553536)"]
#sym_model_2 = ["0.14511992931811196*A - 0.4043209532348489/(A/(B - 1.271755639405068) + 0.35831869683972734)"]
# It 2 eval time: 417.28
# Equation:  (k1*A-k2*B)/(1+k3*A+k4*B)
# Params:    [1.445418808365958, 0.6177106084614741, 0.8589424584395355, 0.418561456953643]
 
# Run 058 -- 2 iterations  (new run 5)
#sym_model_1 = ["2.044642961262954*(A**0.21311365850176778) - 1.7363400929472417*(B**0.1875809893077294)"] #LLM
#sym_model_2 = ["(1.2628579997236296*A - 0.6236587404169529*B)/(1+0.8530989812636526*A)"] #LLM
 
# Run 059 -- 3 iterations  (old run 24)
#sym_model_1 = ["(5.752836485090118*A - 2.603957344354845*B)/(1 + 3.387556245600224*(A**1.006014823342626) + 5.042790917777205*(B**0.42550013494317035))"] #LLM
#sym_model_2 = ["1.2517045815624261 * (A - 1.2055089651831674*B + 0.7719196488954373*(B**0.9441246219617476))/(0.8497191892288849*A + 1.003825847737462)"] #LLM
#sym_model_1 = ["(1.1692278613864966*A - 0.4955282082788667*B)/(1 + 0.6978737701408946*(A**0.9985301425238181) + 0.31343148799953047*(B**1.0101464186901707))"] #LLM
#sym_model_2 = ["(1.5310890064343432*A-0.6591072096374412*B)/(A+0.580083736876701*B)"] #LLM
 
# Run 060 -- 4 iterations  (new run 3, second version)
#sym_model_1 = ["A*(A - 0.5297244693671648)/(0.7026597433484529*A**1.9989352372917633 + B**1.9771219812247693)"]
#sym_model_2 = ["A*(0.053402215 + 0.9683853/(A + 1.6639675*B**2.0/A)) - 0.11733024"]
#sym_model_1 = ["1.5325973880286385*A/(1+0.8504669269198938*A+0.6238367656168647*B) - 0.895504421882607*B/(1+1.3092751225619799*A+0.9190046180362648*B)"] #LLM
#sym_model_2 = ["A*(2.6069816285036778 - 0.39721923896712874/(B + 0.24936486003665875))/(A + B) - 0.7085583342131871"]
#sym_model_1 = ["(A + 0.7332879)*(1.5632261*B + 0.0044458397)*(A - 0.42537308*B - 0.0092611652723942)/((B + 0.021771865)*((A + 0.7332879)*(A + 0.491870656905067*B) + 1.6246616))"]
#sym_model_2 = ["(1.7668637*B + 0.0040426087)*(A - 0.42462242*B - 0.0069876183902015)/((B + 0.016456075)*(A + 0.592961370642067*B + 1.11641622449043))"]
# Equation:  k1*((A**k2)-k3*B)/(1+k4*A+k5*B)
#  Params:    [1.1923385656515042, 0.9834016236615488, 0.4182868194632815, 0.6504649129951952, 0.324964776133907]


# Perform optimization to find the best experimental conditions. 
start_time = perf_counter()

opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)

elapsed_time = perf_counter() - start_time

print('Optimal experiment: ', opt_param)
print(f'Elapsed time: {elapsed_time:.6f} s')
