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
lower_bound = np.array([0.1, 0.1, 0.1])
upper_bound = np.array([10, 2, 3])
to_opt = MBDoE
timesteps = 15
time = np.linspace(0, 10, timesteps)

# Define symbolic models. 

#sym_model_1 = ["NO*(0.0074429349632689915*NO + 0.34526457842504965)"]
#sym_model_2 = ["((0.3916415*NO - 0.048112)*(Ni - Ox*(Ox - 1.1749867) + 0.068432435) - 0.019664856)/(Ni - Ox*(Ox - 1.1749867) + 0.068432435)"]

#sym_model_1 = ["0.38408828*NO - 0.041610032 + 0.0340531301693723/Ni"]
#sym_model_2 = ["((0.3916415*NO - 0.048112)*(Ni - Ox*(Ox - 1.1749867) + 0.068432435) - 0.019664856)/(Ni - Ox*(Ox - 1.1749867) + 0.068432435)"]

#sym_model_1 = ["0.3929224639101116*NO - 0.012018475839001914*Ox"]
#sym_model_2 = ["2.000001468908657*NO*(0.1852476144543285*Ni - 0.28517920476573555)/(Ni - 1.5332616738884997)"]

#sym_model_1 = ["((0.39143693*NO - 0.0052952124*Ni)*(Ox + 0.3495918) - 0.056861002)/(Ox + 0.3495918)"]
#sym_model_2 = ["2.0*(NO - 0.12119137)*(0.19228615*Ni + 0.005218511)/Ni"]

#sym_model_1 = ["2.0*((NO - 0.14136992)*(Ni - 2.3441095) - 0.028774835)*(0.1964774*Ox*(Ox - 1.9118245) + 0.008310057*Ox - 0.0859292255879365)/((Ni - 2.3441095)*(Ox*(Ox - 1.9118245) - 0.3564881))"]
#sym_model_2 = ["(Ni*(0.39170474*NO - 0.05187611) - (0.0051497766*Ni - 0.029013064)*(Ox - 0.43687093))/Ni"]

#sym_model_1 = ["2.0*NO*(0.22303171 - 0.1849662/(NO/(Ox + 0.10448216/(Ox - 2.0662243)) + Ox))"]
#sym_model_2 = ["(0.38945895209354486*NO*(NO - 8.209781068896893) + 0.12208522079158876)/(NO - 8.216078017337944)"]

#sym_model_1 = ["-230.9549346454944*NO/(NO**2.0042032102071534 - 640.2865580927386)"]
#sym_model_2 = ["(Ni*(0.39661604*NO - 0.0575336670501783)*(NO + 73.88114) + 0.100432545)/(Ni*(NO + 73.88114))"]

#sym_model_1 = ["0.39116126014112196*NO - 0.0071347119369386*Ni"]
#sym_model_2 = ["((0.39580145*NO - 0.083427094)*(Ni + 0.74128234) + 0.15900691)/(Ni + 0.74128234)"]

#sym_model_1 = ["0.3908772229825048*NO - 0.00727536677374975*Ni"]
#sym_model_2 = ["((0.39603215*NO - 0.057808)*(Ni + 0.010829897) + 0.008084697)/(Ni + 0.010829897)"]

#sym_model_1 = ["0.3904910235813673*NO - 0.006536715881551304*Ni"]
#sym_model_2 = ["((0.3977465*NO - 0.082602315)*(Ni + 0.49587512) + 0.13506912)/(Ni + 0.49587512)"]

# Exp 2

#sym_model_1 = ["2.0*NO*(0.22130069 - 0.0801779/(NO/(Ni - 0.14856108/Ni) + 0.23032229*Ni))"]
#sym_model_2 = ["(NO - 0.14146928)*(0.39440787*(Ni + 0.063990735)*(NO - Ni + 1.0759327) - 0.024148786)/((Ni + 0.063990735)*(NO - Ni + 1.0759327))"]

#sym_model_1 = ["NO*(0.00795832817573717*NO + 0.3418423401304461)"]
#sym_model_2 = ["2.0*(NO - 0.04301478)*(0.0004728033*NO**2.0 + 0.17709236)"]

#sym_model_1 = ["0.37907144*NO - 0.04222858 + 0.03427672/Ni"]
#sym_model_2 = ["0.3915813*NO - 0.055702776 - 0.163549431662265/((NO - 0.6314278*Ni)*(NO*Ni**2.0 + 0.23472111 + Ox/Ni))"]

# Exp 3

#sym_model_1 = ["0.0091175008*NO**2.0 + 0.32768688*NO + 0.054403354/Ni"]
#sym_model_2 = ["0.009235904*NO**2.0 + 0.3270254*NO - 0.00031041374605184*NO/Ni + 0.056227772899716/Ni"]

#sym_model_1 = ["NO*(0.38156998*NO**2.0 + 0.0477391249066192)/(NO**2.0 + 0.27430904)"]
#sym_model_2 = ["NO*(7.07520002964138*NO**2.0 + 0.39643058*Ox - 0.30067238983078)/(17.847261*NO**2.0 + Ox + 3.264309)"]

#sym_model_1 = ["NO*(0.38142112*NO**2.0 + 0.0154488623242624)/(NO**2.0 + 0.18259452)"]
#sym_model_2 = ["(NO - 0.09426959)*(0.39629987*NO*(Ox + 0.46643975) - 0.0253873766359356)/(NO*(Ox + 0.46643975) + 0.13378412)"]

#sym_model_1 = ["NO*(0.41339351246168554*NO - 0.043311463474301065)/(NO + 0.0879568820062217)"]
#sym_model_2 = ["NO*(3.8127322554384*NO**2.0 + 0.3969084*Ox - 0.15462662461864)/(9.606076*NO**2.0 + Ox + 2.1298954)"]

#sym_model_1 = ["-NO*((0.0022348955 + 0.00021387977/(NO - Ox + 0.069691986))/(NO*Ni - 0.35361132) - 0.39297742 + 0.067258194/(NO + 0.07007645))"]
#sym_model_2 = ["-NO*(-0.39221388 + 0.00023577736/((NO*Ni - 0.35361102)*(NO - Ox + 0.06968773)) + 0.07042017/(NO + 0.07804346))"]

#sym_model_1 = ["0.4011934*NO*(NO/(NO + 0.16732979) + 0.036154598/(NO + Ox - 0.74094874)) - 0.0077905296"]
#sym_model_2 = ["0.4020732*NO*(NO*(NO + Ox - 0.74190724) + 0.038692895*NO + 0.00781344549560655)/((NO + 0.20193489)*(NO + Ox - 0.74190724))"]

#sym_model_1 = ["((0.38294417*NO - 0.0290467480214121)*(NO - 0.052194484) - 4.98461346779018e-05)/(NO - 0.052194484)"]
#sym_model_2 = ["0.39189225*NO - 0.39189225*(NO + 5.1267736e-05/(Ox - 0.53196526))/(5.6003084*NO + 0.6793592)"]

#sym_model_1 = ["NO*(0.416408601003701*NO - 0.06291974759068396)/(NO + 0.0976498849984831)"]
#sym_model_2 = ["NO*(0.3978772 + 0.08933854/(NO + 4.0192294*Ox - 3.2379454642369) - 0.10917482/(0.938492075*NO + 0.061507925*Ox + 0.147688493201287))"]

#sym_model_1 = ["NO*(0.40661415 + 0.023400914/(NO + Ox - 1.0078869) - 0.09323221/(NO + 0.12548706))"]
#sym_model_2 = ["NO*(0.48759926013781485*NO - -1.8892887202132238)/(NO + 6.20737129227955)"]

#sym_model_1 = ["NO*(0.010563811093410012*NO + 0.3278831524496465)"]
#sym_model_2 = ["2.0*(0.005394842*NO + 0.15878859)*((1.03197204181344*NO - 0.036285605)*(NO - 36.0709774394432*Ox + 0.22281599) - 0.025616962)/(NO - 36.0709774394432*Ox + 0.22281599)"]

# Exp 4

#sym_model_1 = ["2.0*NO*(NO*(0.006044152*Ox - 0.00073573807230128) + 0.16433194*Ox - 0.0074664447003716)/(Ox - 0.04543514)"]
#sym_model_2 = ["0.37811244*NO + Ni*(0.005875897*NO + 0.005875897*Ni - 0.07982533) + 0.157013"]

#sym_model_1 = ["NO*(0.38146725*NO**2.0 + 0.047360114273025)/(NO**2.0 + 0.2724909)"]
#sym_model_2 = ["NO**1.999715271513293*(0.4424111903914529 - 0.004203920513431147*NO)/(NO + 0.3353069993908726)"]

#sym_model_1 = ["0.39157967599826005*NO - 0.03693841148301183"]
#sym_model_2 = ["NO*(0.39803369654851645*NO - 0.006956731822641549)/(NO + 0.1387993809802508)"]

#sym_model_1 = ["0.39101762*NO - 0.052949008 - 0.00086802844/(Ni - 1.0707623) + 0.0024669378/(NO + 0.03712307)"]
#sym_model_2 = ["0.39101568*NO - 0.052960098 - 0.0023488218/(NO*(NO*(Ox + 0.019967396) - Ni) - 0.043208607) - 0.0017898708/(Ni - 1.0711681)"]

#sym_model_1 = ["NO*(0.39275432*NO - 0.041794531245649)/(NO + 0.042384572)"]
#sym_model_2 = ["0.3917339572356164*NO - 0.038217435507977834"]

#sym_model_1 = ["NO*(0.4043229309715988*NO - 0.044163573545399376)/(NO + 0.07538074594733783)"]
#sym_model_2 = ["NO*(0.39209616*NO*(NO + 0.76563156) - 0.026928342253984)/(NO*(NO + 0.76563156) + 0.2543526)"]

# Exp 1 with LLM

#sym_model_1 = ["0.0093426174*NO**2.0 + 0.33027568*NO - 0.009085596 + 0.055372606/Ni"]
#sym_model_2 = ["0.39458421869646254*NO - 0.007720527849694207*Ni"]

#sym_model_1 = ["NO**1.9968476282364755*(0.40961804953165526 - -0.00045061930997176405*NO)/(NO + 0.22832137692163718)"]
#sym_model_2 = ["((0.3903444*NO - 0.054100633)*(NO + 0.112036705)*(-NO + Ni + 5.1160955) + 0.040746576414168)/((NO + 0.112036705)*(-NO + Ni + 5.1160955))"]

#sym_model_1 = ["0.774026144633672 * (NO**1.4404549973708596) / ((NO**0.6113888301467968 + 1.3392241036906447)*(1 + -0.0042461628485022775* Ni + 0.008380643739783*Ox))"]
#sym_model_2 = ["NO*(0.39794220069960107*NO - 0.006813375557586882)/(NO + 0.13835949250731883)"]

#sym_model_1 = ["0.3966111164049063*(NO - 0.07729349747729619*Ni**0.3416724091154892)"]
#sym_model_2 = ["NO*(0.39452465388472213*NO - 0.010020137821428847)/(NO + 0.14793611550707797)"]

# Exp2 with LLM

#sym_model_1 = ["2.0014347370617824*NO*(0.06819654949640695*NO + 0.17533906567455296*Ni)/(0.30928978329500445*NO + Ni)"]
#sym_model_2 = ["0.4031029409122724*NO - 0.06685266205570804"]

#sym_model_1 = ["NO*(8.573718047874888*NO*(NO + Ni) + NO - -2.1294386504285416)/(22.15630522695608*NO*(NO + Ni) + 27.43664394043415)"]
#sym_model_2 = ["NO*(0.38149214*NO**2.0 + 0.047626413444357)/(NO**2.0 + 0.27371255)"]

# Exp3 with LLM

#sym_model_1 = ["2.0015088193953128*NO*(0.08049673429747832*NO + 0.17447803962039835*Ni)/(0.36850096070911337*NO + Ni)"]
#sym_model_2 = ["0.40311364303554703*NO - 0.06690321171508556"]

#sym_model_1 = ["NO*(0.3814427*NO**2.0 + 0.047204951277756)/(NO**2.0 + 0.27189428)"]
#sym_model_2 = ["NO*(0.002879492374375502 + 0.33161158279922776/(NO - (NO - 1.5256166903842598)/(NO + Ox)))*(NO + 0.09275795863837996)"]

# Exp4 with LLM
#sym_model_1 = ["0.011498044136203086*NO*(NO + 28.31070004206571)"]
#sym_model_2 = ["0.3945850331568009*NO - 0.00772078442806151*Ni"]

#sym_model_1 = ["2.0*NO*(Ni*(0.0030118914*NO + 0.17361222) + 0.00354960346807458)/Ni"]
#sym_model_2 = ["2.0*NO*(0.18662071*Ni**2.0 - Ni*(NO*(0.0033076934*NO - 0.04877829) + 0.13927214) + 0.0090363856596023)/(Ni**2.0 + 0.04842113)"]

#sym_model_1 = ["NO**2.002008464700583*(Ni + 202.66081535842358)/(510.73354798989345*NO + 116.35410963832095)"]
#sym_model_2 = ["NO**2.0*(0.9614531*Ox - 0.048347034485678)/(2.3820097*NO*(Ox - 0.05028538) + 0.4818278*Ox + 0.007964445982436)"]

#Exp5 with LLM
#sym_model_1 = ["0.39795113*NO - 0.060053613 + 0.033282053/Ni"]
#sym_model_2 = ["0.4031136430365888*NO - 0.0669032117232502"]

#sym_model_1 = ["0.3440515185139848*(NO**1.0865924451633364)/((1+NO*Ni)**0.007839731958098686)"]
#sym_model_2 = ["NO*((NO + 0.22524881)*(0.0023893996*Ni + 0.38771433) - 0.083055906)/(NO + 0.22524881)"]

# Experiment 5 without LLM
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

# Experiment 6 without LLM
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

sym_model_1 = ["0.3988559842488665*NO - 0.004158207220884933*Ni - 0.032600036744911326"]
sym_model_2 = ["((0.41094697*NO - 0.091497354)*(NO*Ni*(Ox - 0.19722451) + 1.9127663) + 0.13731778)/(NO*Ni*(Ox - 0.19722451) + 1.9127663)"]
# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)