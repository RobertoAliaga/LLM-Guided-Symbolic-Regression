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
number_parameters = 3
lower_bound = np.array([0.1, 0.1, 0.1])
upper_bound = np.array([10, 2, 3])
to_opt = MBDoE
timesteps = 15
time = np.linspace(0, 10, timesteps)

# Define symbolic models. 

# Run 9 without LLM
#sym_model_1 = ["0.40311364294836705*NO - 0.06690321074549109"]
#sym_model_2 = ["0.39796895*NO - 0.060123738 + 0.03339216/Ni"]

#sym_model_1 = ["((0.40062132*NO - 0.050190512)*(-NO + Ox + 0.26046652) + 0.0033217176219678)/(-NO + Ox + 0.26046652)"]
#sym_model_2 = ["0.39481202927093734*NO - 0.040593845498424375"]

#sym_model_1 = ["0.39550253775889244*NO - 0.04288670579712022"]
#sym_model_2 = ["((0.3843557*NO - 0.035141207)*(Ni - 0.32257783) + 0.00042904527533698)/(Ni - 0.32257783)"]

#sym_model_1 = ["0.3992995203558843*NO - 0.0037403144714119882*Ni - 0.034396249962745755"]
#sym_model_2 = ["((NO - 0.2540164)*(0.40332797*NO - 0.00584538427318157*Ni - 0.023535725) - 3.94744733032989e-05)/(NO - 0.2540164)"]

#sym_model_1 = ["0.39968630215016615*NO - 0.003319840768310766*Ni - 0.03920198764580789"]
#sym_model_2 = ["0.4042271*NO - 0.07444043 + 0.099577904/(Ni**2.0 + 2.03343148435984*Ni*(Ox - 1.4480186) - Ox + 2.171324)"]

#sym_model_1 = ["NO*(0.40649118167101356*NO - 0.037082179477529065)/(NO + 0.12530551089951647)"]
#sym_model_2 = ["NO*(0.4001933040167504 - 0.002738878183249563/(NO + Ni - Ox - 0.11200934598324956)) - 0.057187925983249566"]

# Run 10 without LLM
#sym_model_1 = ["0.40311364304292535*NO - 0.06690321170103958"]
#sym_model_2 = ["0.40457344*NO + 0.0273241/(0.08356704 - Ox/Ni)"]

#sym_model_1 = ["0.4030523124574457*NO - 0.06597510617579426"]
#sym_model_2 = ["NO*(0.3982937309536267 + 0.008132172745629255/(Ox + 0.4593532151033191/Ni)) - 0.06635301878995387"]

#sym_model_1 = ["0.40227874796866686*NO - 0.06748210293275375"]
#sym_model_2 = ["NO*(0.004028168452005408*NO + 0.37175762819592134) - 0.03554629842324483"]

#sym_model_1 = ["0.39850365832493007*NO - 0.004630676350698323*Ni - 0.03028684452881065"]
#sym_model_2 = ["(NO - 0.18024012)*(0.3966546*NO + 0.3966546*Ni - 0.46779408910182)/(NO + Ni - 1.4244667)"]

#sym_model_1 = ["0.39907127085051786*NO - 0.0037653177678229786*Ni - 0.03711695114933668"]
#sym_model_2 = ["0.3967163605311617*NO - 0.049603679946134877"]

#sym_model_1 = ["0.39714326117624343*NO - 0.05192926505929578"]
#sym_model_2 = ["0.40546846*NO - 0.06959371 + 0.02987099/Ni"]

#sym_model_1 = ["0.3988559842488665*NO - 0.004158207220884933*Ni - 0.032600036744911326"]
#sym_model_2 = ["((0.41094697*NO - 0.091497354)*(NO*Ni*(Ox - 0.19722451) + 1.9127663) + 0.13731778)/(NO*Ni*(Ox - 0.19722451) + 1.9127663)"]

#sym_model_1 = ["NO*(0.4045905560663929*NO - 0.0016277630854435613*Ni - 0.019506144319006425)/(NO + 0.1325445115120752)"]
#sym_model_2 = ["-NO*(-0.0014506946929078363*NO - 0.39473420932294334)*(NO - 0.0014251755778124926*Ni)/(NO + 0.18412062230168544)"]

#sym_model_1 = ["0.39832310075255045*NO - 0.004261153519932148*Ni - 0.029069330882152"]
#sym_model_2 = ["0.39428859282647827*NO - 0.04306822794473509"]

#sym_model_1 = ["0.39851109640963234*NO - 0.004197638666471033*Ni - 0.02936327694603705"]
#sym_model_2 = ["(NO - 0.24121049622470805)*(NO - 0.07331664083851845)/(2.5095267381991415*NO - 0.4392186874847304)"]

#sym_model_1 = ["0.39846953738767454*NO - 0.004264096559402772*Ni - 0.028763581850558793"]
#sym_model_2 = ["0.4068154039273814*NO*(NO - 0.018450836072618586*Ni)/(NO + 0.08484833607261859)"]

## Run 11 without LLM
#sym_model_1 = ["0.4031136429727292*NO - 0.06690321125495494"]
#sym_model_2 = ["-(NO - 0.18737175313624801)*(0.0002009749039880227*NO + 0.0025274690319700586*Ni - 0.4163181107974293)"]

#sym_model_1 = ["0.40276695349965586*NO - 0.06978007421216224"]
#sym_model_2 = ["0.39364229713355486*NO - 0.09526676273338332/(NO - 0.5374822171654795/(Ni - Ox) + 0.6022143820964454/NO)"]

#sym_model_1 = ["0.40227974901332464*NO - 0.06752187947606882"]
#sym_model_2 = ["0.4022582606663087*NO - 0.0010293226186444888*Ni - 0.06132288208508253"]

#sym_model_1 = ["(-36.77270715046366*NO - -3.3813162448518885)/(NO + -98.89703328808406)"]
#sym_model_2 = ["0.399449975742345*NO - 0.0038089262225201098*Ni - 0.03558571195142165"]

#sym_model_1 = ["0.3996429028973821*NO - 0.0036551258488472264*Ni - 0.0389019786674484"]
#sym_model_2 = ["0.40819660583506023*NO + Ni*(0.0012130020655200897*Ni - 0.021362484379957466)"]

#sym_model_1 = ["NO*(0.3946293069988135 + 0.13636354624460814/(NO*(-NO + NO/(0.24661152865257102 - Ni)) - 0.6930998312660873))"]
#sym_model_2 = ["0.3988922712667578*NO - 0.00440492963939351*Ni - 0.032411076572280866"]

#sym_model_1 = ["0.39850994595105615*NO - 0.0047262125288506165*Ni - 0.029498235063504755"]
#sym_model_2 = ["0.4053431*NO - (0.007131387 - 0.00023285298/(Ox - 2.7216675))*(Ni + 3.3396554 + 0.42897713/(-NO + Ox + 1.512083))"]

#sym_model_1 = ["0.40363413*NO - 0.07343035 - 0.000720710212450716/(Ni - 0.32330745) + 0.00609324629565132/(NO + 0.05442055)"]
#sym_model_2 = ["NO**2.0*(-0.0078506805 + 0.04321044/(NO + Ni - 0.43722647) + 0.90058994/(2.0*NO + 0.8014039))"]

#sym_model_1 = ["NO**1.987340068233511*(0.46576928823562724 - 0.004917994311697139*NO)/(NO + 0.4322850877154138)"]
#sym_model_2 = ["0.3989046156327724*NO - 0.004546994398354609*Ni - 0.033914019285850854"]

#sym_model_1 = ["0.3991350059814902*NO - 0.004309299369455387*Ni - 0.036136003246076354"]
#sym_model_2 = ["NO*(0.39240623 - 0.06692423/(NO + 0.102875814)) - 0.00015374192/(Ni - 0.32295924)"]

#sym_model_1 = ["0.39932807745719145*NO - 0.004192152139733333*Ni - 0.03770424140148971"]
#sym_model_2 = ["((0.4127158*NO - 0.115440756)*(Ni + 2.025736) + 0.23239246)/(Ni + 2.025736)"]

#sym_model_1 = ["0.39895256414665486*NO - 0.004509577842415168*Ni - 0.03524187463703682"]
#sym_model_2 = ["0.3900398*NO - 0.057388425 + 0.00354392811112746/(NO - 0.0067454604/(Ni - 0.28430134))"]

#sym_model_1 = ["0.3990567440221466*NO - 0.004481893217498719*Ni - 0.03530050675479178"]
#sym_model_2 = ["0.39132026*NO - Ni/(2738.93098701897*Ni - 884.521766900813) - 0.0607864 + 0.0011151072/(0.2907626*NO + 0.011475897)"]

# Run 12 without LLM
#sym_model_1 = ["0.40310296178235167*NO - 0.06685275725025663"]
#sym_model_2 = ["-(NO - 0.1877599800711684)*(5.6907260172100365e-05*NO + 0.002290272436002023*Ni - 0.4146748378254489)"]

#sym_model_1 = ["0.4026853862139742*NO - 0.06969206170235667"]
#sym_model_2 = ["0.4052273*NO - 0.07538252 + 0.029521975859624/Ni"]

#sym_model_1 = ["0.3987316060420986*NO - 0.003933322571789193*Ni - 0.031062698909739388"]
#sym_model_2 = ["0.40816975*NO - 0.0872154305110975 + 0.08107340231893/(NO/(NO*Ox - 6.294666) + Ni + 0.99497443)"]

#sym_model_1 = ["0.3990686956107275*NO - 0.004049099231548659*Ni - 0.033603589974941596"]
#sym_model_2 = ["(0.41088265 - 0.0009906327/(Ox - 0.015777897))*(NO - 0.046307724/(Ni*Ox - 0.39457282)) - 0.07570627"]

#sym_model_1 = ["0.39814124513757765*NO - 0.006522469303244952*Ni + 0.003762167884987582*Ox + -0.030061320569831206"]
#sym_model_2 = ["0.39827697557924485*NO - 0.004642554645785516*Ni - 0.02752739585551613"]

#sym_model_1 = ["0.40081078*NO - (0.0051838513 + 0.030610597/(NO*(NO - 1.6283556) + Ni + 0.14706129))*(Ni - 0.02241889)"]
#sym_model_2 = ["((Ni - 0.19082135)*(0.4039942*NO - 0.006118133*Ni - 0.023851868) + 5.217953e-05)/(Ni - 0.19082135)"]

#sym_model_1 = ["0.3984017035757811*NO - 0.004401770814166192*Ni - 0.03011090445366696"]
#sym_model_2 = ["0.40788442*NO - 0.07959241 + 0.08754901/(Ni**3.0 + 1.1517957 - 0.118696265/(5.437257*NO - 1.2522231))"]

#sym_model_1 = ["0.3986044251852227*NO - 0.004420518577462894*Ni - 0.03065932203553123"]
#sym_model_2 = ["0.3932791304503962*NO - 0.039748516288967174"]

#sym_model_1 = ["0.3988380543353602*NO - 0.004223980435172221*Ni - 0.031143549394044037"]
#sym_model_2 = ["((0.40713823*NO - 0.12309417)*(Ni + 4.3812966) + 0.513296795646359)/(Ni + 4.3812966)"]

#sym_model_1 = ["0.3987896790126838*NO - 0.004309960577319912*Ni - 0.03110673918636608"]
#sym_model_2 = ["((0.40693006*NO - 0.13654175)*(Ni + 5.643714) + 0.73564297)/(Ni + 5.643714)"]

#sym_model_1 = ["0.39862818314676035*NO - 0.004501445396233862*Ni - 0.029364173506155673"]
#sym_model_2 = ["NO*(0.3979059*NO**2.0 - 0.0982033890690505*NO + 0.00451505243170303)/(1.0*NO**2.0 - 0.074386195*NO - 0.018296356220581)"]

#sym_model_1 = ["0.3985944924197407*NO - 0.004549440135837151*Ni - 0.028940959628948004"]
#sym_model_2 = ["NO*(0.3979059*NO**2.0 - 0.0982033890690505*NO + 0.00451505243170303)/(1.0*NO**2.0 - 0.074386195*NO - 0.018296356220581)"]

#sym_model_1 = ["0.3985753409248793*NO - 0.004580801416241898*Ni - 0.02867031395154817"]
#sym_model_2 = ["0.40850505*NO - 0.094238858186916*(Ni + 0.0009334729/(NO - 0.2541022))/(Ni + 1.4021453)"]

# Run 14 with LLM
#sym_model_1 = ["0.4096944557548674*(NO**2)/(0.2635336548055583+NO) - -0.0011143515353874802*Ni"] #LLM
#sym_model_2 = ["0.4031172523669672*NO - 0.06690680251082987"]

#sym_model_1 = ["NO*(0.4030569120060452*NO - 0.019673558792216873)/(NO + 0.12965100083878242)"]
#sym_model_2 = ["NO*(-Ox/((12.8051368062401*NO + 1.5391713)*(Ox - 0.009512333000000019)) + 0.40598726)"]

#sym_model_1 = ["(NO*(0.40022567*NO - 0.102265964867075) - 0.035746906*NO + 0.00908698754696382)/(NO - 0.25420347)"]
#sym_model_2 = ["0.39260309040210534*NO - 0.03364513369392703"]

# Run 15 with LLM
#sym_model_1 = ["0.40312124414679296*NO - 0.06690884472578938"]
#sym_model_2 = ["-(NO - 0.1884746223402123)*(-0.00010474597736257721*NO + 0.0019069275638781491*Ni - 0.41233497691794374)"]

#sym_model_1 = ["0.40269830887460834*NO - 0.06975940078196281"]
#sym_model_2 = ["0.3751131885766472*(NO)/(1 + -0.008705961471611798*NO) - 0.19486836870584448*Ni*(Ox**0.5)/(1+9.70183245593357*Ni)"]

# Run 16 with LLM
#sym_model_1 = ["0.40311364269180083*NO - 0.06690321347319879"]
#sym_model_2 = ["0.04631147907537983*NO*(8.761017109148973-1.4552211202168586/NO)/(1+0.0016380947297715187*Ni)"] #LLM

#sym_model_1 = ["0.6742384043405814*(NO**1.4611749292758758)/(1.056392666874535*(NO**0.5681666872072383) + 1)"] # LLM
#sym_model_2 = ["0.40272151632669606*NO - 0.06983701655929041"] 

#sym_model_1 = ["0.40567428*NO - 0.07621698 + 0.027703112/Ni"]
#sym_model_2 = ["0.3908569*(NO - 0.23899494)*(NO + 0.00026452218/(NO + Ni - 0.8338634))/(NO + 0.015386921) + 0.042606093"]

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)