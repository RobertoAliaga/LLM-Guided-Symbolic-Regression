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

# Experiment 8 without LLM
#sym_model_1 = ["0.00988666851836419*T*(B + H**1.9997907367653727 - T)"]
#sym_model_2 = ["H*(-0.0420190300919766*M + 0.04065804515052806*T + 0.1376598132202292) + 0.05242525412138402*M"]

#sym_model_1 = ["(-0.3457597*B + H + 0.882192)*(-0.0025898744*M*(H + M) + 0.03882152*T + 0.11399653)"]
#sym_model_2 = ["(-0.3929194*B + H + 0.7769616)*(-0.00282352*M*(H + M) + 0.038355734*T + 0.11921545) + 0.033453885"]

#sym_model_1 = ["H*T/(4.316773725182638*B - -0.16495995493816445*H + 2.6336512605295423*T)"]
#sym_model_2 = ["0.35639822010968664*H*T/(1.5877912369619607*B + T)"]

#sym_model_1 = ["H*T*(-0.004924077630281399*B + 0.026491304407477254*T + 0.227305168322416)/(B + T)"]
#sym_model_2 = ["0.35264651385218027*H*T/(1.4888896973933172*B + T)"]

#sym_model_1 = ["0.21789639065886293*H*T/(B + 0.01127417372760283*H + 0.575366902135544*T)"]
#sym_model_2 = ["0.21310745970832418*H*T/(B + 0.0012783116285145178*H**2.0037475124905892 + 0.5553364845384808*T)"]

#sym_model_1 = ["H*T/(4.498050741930082*B + 0.07116094002498861*H + 2.6380401777134366*T)"]
#sym_model_2 = ["H*T/(4.642307030508797*B + 2.6770780389988014*T + 0.015331460326795426*(B - H)*(5.594044415789893*B - H))"]

# Experiment 9 without LLM
#sym_model_1 = ["H*(-0.042052053409672836*M + 0.04063377709022308*T + 0.13772360017790264) + 0.05246537583581829*M"]
#sym_model_2 = ["H*(-0.03911560485481512*M + 0.037235692640686366*T + 0.1148473319583622) + 0.28882848016126594"]

#sym_model_1 = ["0.2215593737634942*T/(-0.28646872707204446 + 0.037474947011440066/(T - -0.0034424975637337672) + (M + T)/H)"]
#sym_model_2 = ["(0.21219472388626492*H*T - 0.01005998032787591)/(B + 0.08409607521169639*H*T - -0.05837977197307287)"]

#sym_model_1 = ["0.35035721995235464*H*T/(1.549198860985796*B + T)"]
#sym_model_2 = ["H*T*(-0.022545708238068746*B + 0.4000130490768183*M - 0.00424748741236026*T)/(M*(1.8257014154965927*B + T))"]

#sym_model_1 = ["(T - 0.038807246756025794)*(-0.05362487680828349*B + 0.2906093125475517*H + 0.04673264760791184*T)/(B + T)"]
#sym_model_2 = ["(-0.023302697455189612*B + 0.35267573950497*H*T - -0.020929973285247715*T)/(1.529426565668211*B + T)"]

#sym_model_1 = ["31.383117615286736*H*M*T/(B + M*(142.7636140900532*B + H + 81.61792305596559*T) + 14.00812615354536)"]
#sym_model_2 = ["(-0.01674738427784247*B + 0.37052181951809027*H*T - -0.009233270979437344*T)/(1.6558941036713106*B + T)"]

#sym_model_1 = ["(-0.02234413892698781*B + 0.23807058135716744*H*T - -0.022189977100455185*T)/(B + 0.6971807929894983*T)"]
#sym_model_2 = ["0.4047980135313154*H*T*(12.345553094414146*B + H)/(H + (1.8714795316991433*B + T)*(12.361286423597937*B + H))"]

#sym_model_1 = ["H*T/(4.452730665640763*B + 0.12594612653843737*H + 2.5908343820254647*T)"]
#sym_model_2 = ["0.22776837657289478*H*(-0.009289332043770835*B + 0.9905989801719854*T)/(B + 0.6139306778717935*T)"]

# Exp 10 without LLM

#sym_model_1 = ["0.04354029495377272*(H - 0.802579456909972)*(-M + T + 3.00895288589598) + 0.2613458994379177"]
#sym_model_2 = ["0.03783382324852957*H*(-M + T + 2.934708376758137) + 0.2787805714309196"]

#sym_model_1 = ["-0.5759167694613546*H*(T + 0.007280295668957272)/(H - 16.001593637294835)"]
#sym_model_2 = ["-0.586745148947196*H*T/(H - 16.11536321380434)"]

#sym_model_1 = ["-H*T/(1.7834894260835967*H - 27.96445603432519)"]
#sym_model_2 = ["0.40450436*(H*T + 0.07763835/(B - 1.883486))/(1.522769167914*B + T + 0.97751176) - 0.00786416"]

#sym_model_1 = ["H*T/(4.554720869610463*B + 2.7043265538527956*T)"]
#sym_model_2 = ["H*T/(B*(-0.0333412741879964*B + 4.670735277203437) + 2.753193146965808*T)"]

#sym_model_1 = ["(-0.010119855157939017*B + 0.22190555211845978*H*T - -0.01173757191228849*T)/(B + 0.6048392097287841*T)"]
#sym_model_2 = ["0.21682126986588823*H*T/(B + 0.5743659499999832*T)"]

#sym_model_1 = ["76.06860545060663*H*T/(357.0448876105138*B + H*T*(H - 6.4288453818287925) + 203.64849165949119*T)"]
#sym_model_2 = ["0.36873679978589724*H*T/(1.678293137643124*B + T)"]

#sym_model_1  = ["(-0.017360046735432247*B + 0.2337471777145725*H*T - -0.017658224173200985*T)/(B + 0.672359855678845*T)"]
#sym_model_2 = ["0.18586355047419487*H*T*(B + 4.48928101370619)/(B*(B + 4.502638731522344) + 2.428930872699799*T)"] # Se repetia con la iteracion 5

#sym_model_1 = ["(-0.01646505680364516*B + 0.23224736888741385*H*T - -0.01582667804368639*T)/(B + 0.6611431574062406*T)"]
#sym_model_2 = ["0.23222062393976747*H*T/(B + 0.5351341621745728*T + 0.4133108063231597)"]

# Exp 11 without LLM

#sym_model_1 = ["H*(-0.03872976609136311*M + 0.0375445496793239*T + 0.11511595206101931) + 0.27763891477539143"] # Modelo n°1 no corre 
#sym_model_2 = ["H*(-0.041467424986838065*M + 0.0408634128514654*T + 0.13671050324309664) + 0.05033528296099035*M"]

#sym_model_1 = ["0.36890315791237815*H*T/(1.6948267072635688*B + T)"]
#sym_model_2 = ["0.3652386682357203*H*T/(1.6472722871276433*M + T - 0.7672243546479179)"]

#sym_model_1 = ["0.35035505323764354*H*T/(1.551528246115641*B + T)"]
#sym_model_2 = ["H*T/(4.928207033867719*B + 0.35338399389017944*H*T + 0.991565041995269)"]

#sym_model_1 = ["(-0.01740425586688129*B + 0.3676170197056932*H*T - -0.011061116312130892*T)/(1.6408012653906117*B + T)"]
#sym_model_2 = ["0.37514607320958393*H*T/(1.7303291337495708*B + T)"]

#sym_model_1 = ["0.21687029447358352*H*T/(B + 0.5753010096240433*T)"]
#sym_model_2 = ["0.21953909*H*T*(1.3716053*B - M + 0.5060993)/((1.03150962774984*B + 0.534575*T + 0.0869934475413916)*(1.3716053*B - M + 0.5060993) + 0.01740252782125)"]

#sym_model_1 = ["0.21755041366305677*H*T/(B + 0.5761732206737373*T)"]
#sym_model_2 = ["0.37725428*H*(T*(B + 0.01605841) - 0.011285362)/((B + 0.01605841)*(1.7961065*B + T))"]

#sym_model_1 = ["(-0.02144077100256813*B + 0.35737455399749046*H*T - -0.01677547826925014*T)/(1.552958494566351*B + T)"]
#sym_model_2 = ["H*T*(0.4098925976820127*M - 0.051820406289915986)/(M*(1.8570873243285364*B + T) - 0.029109476955463953)"] #IC N°2 se repite con It4, se cambia por el siguiente

#sym_model_1 = ["(-0.02242715069361065*B + 0.3562686277723984*H*T - -0.01730405361511136*T)/(1.5434535938547294*B + T)"]
#sym_model_2 = ["T*(-0.04091554403721059*B + 0.3114743441653412*H + 0.03211468883714003*T)/(1.185353223856592*B + T)"] # Mismo caso anterior

#sym_model_1 = ["(-0.023838023576043796*B + 0.3546263257739874*H*T - -0.018891604880125583*T)/(1.5294909026877939*B + T)"]
#sym_model_2 = ["0.2179768234434165*H*M*T/(M*(B + 0.0014236790392684062*H + 0.5587464609579583*T) + 0.13079557106617268)"]

#sym_model_1 = ["(-0.015036065192452949*B + 0.2306533718262556*H*T - -0.011743975554775507*T)/(B + 0.6469757421427786*T)"]
#sym_model_2 = ["0.21659825281113065*H*M*T/(B*M + T*(0.5537260565918876*M + 0.03114551233739548))"]

#sym_model_1 = ["0.38310257*H*T*(B + 0.11838168)/((B + 0.11838168)*(1.71446979935731*B + T) + 0.105406374)"]
#sym_model_2 = ["(-0.02203344092984026*B + 0.3557987337069551*H*T - -0.016646449625211467*T)/(1.5382744271855766*B + T)"]

# Exp 12 without LLM

#sym_model_1 = ["T*(0.09045182941737279*H - 0.029299072510608*M - 0.03902314524715082*T)"]
#sym_model_2 = ["T*(0.2299473645097677*H + 0.4655352899717594*M - 3.5590852122118277)/(H + M - 11.356211255126393)"]

#sym_model_1 = ["0.3516763254004835*H*T/(1.553990299072973*B + T)"]
#sym_model_2 = ["-(0.09744243*B*T*(B - 1.4529827) - H)*(-0.01582690309376*M + 0.054206*T + 0.0517094965949) + 0.083069965"]

#sym_model_1 = ["H*T*(-0.012104849419619299*B + 0.0017122209986916669*M - 0.00567537093579352*T + 0.09503680198690025)"]
#sym_model_2 = ["H*T*(-0.010704309578119171*B - 0.005234639777089869*T + 0.09569079332224643)"]

#sym_model_1 = ["(-0.07472910669117912*B + H*T - -0.06493079542454872*T)/(4.279219433807602*B + 2.855673079259787*T)"]
#sym_model_2 = ["H*T/(4.553732986756819*B + 2.6793161281270352*T)"]

#sym_model_1 = ["0.36565796739958517*H*T/(1.6552441136799185*B + T)"]
#sym_model_2 = ["0.36207654287322216*H*T/(1.6986734782780168*B - 0.08954143420081286*M + T)"]

#sym_model_1 = ["(-0.01963004607118603*B + 0.36144427921627315*H*T - -0.012540211716519088*T)/(1.5767986446743387*B + T)"]
#sym_model_2 = ["H*M*T/(M*(4.427793540991038*B + 2.5554267516914884*T) + 1.9271762531339225)"] # Se cambia por el siguiente porque repite resultado

#sym_model_1 = ["(-0.014762658458692176*B + 0.2312049911174412*H*T - -0.012619845955326116*T)/(B + 0.6514587015332224*T)"]
#sym_model_2 = ["H*T*(0.3819525246381707*M - 0.0006923654292700096)/(M*(1.7701362754099608*B + T))"] # Se cambia por el siguiente porque repite resultado

#sym_model_1 = ["(-0.016353014055959892*B + 0.36707022320249516*H*T - -0.010199159857638675*T)/(1.6276877487528358*B + T)"]
#sym_model_2 = ["H*M*T/(0.11043840996255244*H + M*(4.600996352952013*B + 2.5716046648970154*T))"]

#sym_model_1 = ["0.21562713865131522*H*T/(B + 0.5648904273835276*T)"]
#sym_model_2 = ["0.38948536152256824*H*M*T/(M*(1.7307925922575162*B + T) + 0.30728316691749114)"]

#sym_model_1 = ["0.3786971398445643*H*T/(1.750813232453663*B + T)"]
#sym_model_2 = ["H*T/(4.321867471601855*B + 2.371974075348797*T + 1.3872595862054498)"]

#sym_model_1 = ["H*T/(4.535013024618538*B + 0.015226108930403482*H + 2.5130235123737346*T + 0.477285358725413)"]
#sym_model_2 = ["H*T/(4.565880439628627*B + 0.070610131186504*H + 2.563165320552436*T)"]

sym_model_1 = ["(-0.018847630947370284*B + 0.23692997347474812*H*T - -0.018275051827566956*T)/(B + 0.6922040123103592*T)"]
sym_model_2 = ["0.3898653569874057*H*T/(1.8325570277804832*B + T)"]

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)