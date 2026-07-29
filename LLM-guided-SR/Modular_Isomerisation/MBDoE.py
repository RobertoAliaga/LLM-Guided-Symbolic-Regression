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
# Exp1 without LLM
#sym_model_1 = ["(1.9455453922413801*A - B + 0.21957257596986596)/(1.2493182977387012*A + 2.1318018221885935)"]
#sym_model_2 = ["(A - 0.22550338773946)*(2.0636104901079952*A - B)/(1.5755525425576624*A**1.9781440833388306 + B)"]

#sym_model_1 = ["(2.73518511114672*A - 1.1742954416822935*B)/(1.797757757534779*A + B)"]
#sym_model_2 = ["(3.64471403287291*A - 1.5743397*B + 0.036499943253002)/(2.3145697*A + B + 2.64763489108818)"]

#sym_model_1 = ["A*(0.032100101932033775 + 5.78525766163375/(2.4336268578817504*A + B)) - 1.2814988243719156"]
#sym_model_2 = ["(2.6622519786262098*A - 1.1519960578588502*B)/(1.7652760727007712*A + B)"]

# Exp2 without LLM
#sym_model_1 = ["(1.9090470772236217*A - B + 0.24484755612170833)/(1.2324997828843844*A + 1.9838678061369581)"]
#sym_model_2 = ["(A - 0.583519804470563*B)/(A - 1.8858422649886233 + 3.086742832764742/A) + 0.08611483262249443"]

#sym_model_1 = ["2.524195*(A - 0.22365315)/(A + 0.90711087*B + 0.98736113 - 0.7844574/A) - 0.6215151"]
#sym_model_2 = ["(A**2.0*(2.600276*A + 0.1709498150542) - (0.6083167*A + 0.092008971512392)*(A*(A + B + 1.495865) - 0.73919266))/(A*(A*(A + B + 1.495865) - 0.73919266))"]

#sym_model_1 = ["(3.02469939081713*A - 1.288997244*B - 0.0211803923662073)/(1.622938*A + B + 2.6725138720465)"]
#sym_model_2 = ["(2.5326295666602396*A - 1.0870616217597155*B)/(1.6238159583636955*A + B)"]

#sym_model_1 = ["(0.0299811257635344*A*(A + B) + 3.6849312*A - 1.68583656*B + 0.115836121279416)/(0.19141486*A*(A + B) + B + 6.0623417)"]
#sym_model_2 = ["(0.0380580018644114*A*(A + B - 1.5206425) + 3.946991*A - 1.81095731*B + 0.17192726142861)/(0.23414806*A*(A + B - 1.5206425) + B + 7.140017)"]

#sym_model_1 = ["2.7840416*(A + 0.26346496)/(A + 0.62262285*B + 0.71237993 + 0.0216414643497532/(B + 0.0045651854)) - 1.10748801786426"]
#sym_model_2 = ["(A - 0.43600576200872*B)*((0.11462362986044858 - 0.0066290263848377586*A)*(A + B) + 1.1163482297370284)/(A + B)"]

#sym_model_1 = ["(A - 0.4291157*B)*(-0.05658443*A + 0.05658443*B + 2.3545794)/(A + B + 2.070578)"]
#sym_model_2 = ["(A - 0.43096858267406224*B)/(0.5580846126447787*A + 0.32895267049924376*B + 0.7588559588433597)"]

#sym_model_1 = ["(2.85452301341324*A - 1.2380534*B + 0.0672546386351351)/(1.6556814*A + B + 1.70305012366322)"]
#sym_model_2 = ["-0.9767607 + 3.7662501/(1.4705518 + (B + 0.12564707/(B + 0.017597955))/A)"]

#sym_model_1 = ["(A - 0.24208686)*(2.3158138*A - B)/((A - 0.24208686)*(1.19137880174933*A + 0.656007420755944*B + 2.3563492) + 0.027535481)"]
#sym_model_2 = ["(2.0*A - 0.47208282)*(2.3158138*A - B)/((2.0*A - 0.47208282)*(1.19137880174933*A + 0.656007420755944*B + 2.3563492) + 0.019797416)"]

#sym_model_1 = ["(A - 0.44327906*B)*(0.030989375*B + (0.0019442803*A - 0.052523475)*(A + B) + 0.46954468) + 0.026631014"]
#sym_model_2 = ["(A - 0.44652766*B)*(A*(0.0016958748*A + 0.0020602422*B - 0.05027357) - 0.022400187*B + 0.4686053) + 0.027677825"]

# Exp3 without LLM
#sym_model_1 = ["(1.8827453961241913*A - 0.6448186877251314*B - 0.22073214253169582)/(A + B + 1.1761941083862941)"]
#sym_model_2 = ["(1.7879547859004001*A - B + 0.4376766963911347)/(A + 2.8085179919295924)"]

#sym_model_1 = ["(1.4523329938458347*A - 0.6127164908542987*B)/(A + 0.4769118417451895*B)"]
#sym_model_2 = ["A*(2.2350833*A - B)*(B + 0.5848899)/(A**2.0 + A*(A + B)*(B + 0.5848899) + 0.47516987*B + 0.277922057747313)"]

#sym_model_1 = ["-(0.0037783089 + 3.2090125/(1.9726658*A + B + 2.8214986))*(B + 1.5812261) + 1.7831262"]
#sym_model_2 = ["(3.48441698241416*A - 1.4900932*B + 0.0073161383760274)/(1.9654462*A + B + 2.83442638413488)"]

#sym_model_1 = ["(3.0028539520480644*A - 1.2519053387856014*B)/(2.066540631305169*A + B)"]
#sym_model_2 = ["-1.052341231381847 + 3.8891234960961807/(-0.017419812980118528*B + 1.5242918609993086 + B/A)"]

# Exp 4 without LLM
#sym_model_1 = ["(1.5014546223045193*A - 0.8002787893918462*B + 0.22304014526106622)/(A + 1.3562915114116956)"]
#sym_model_2 = ["(1.8129675876389901*A - 0.605254156138591*B - 0.26268754121273563)/(A + B + 0.7864911551097817)"]

# Exp 5 without LLM
#sym_model_1 = ["A*(A - 0.5269157334057196)/(0.695371724438059*A**2.019918319310328 + B**1.9625027930355425)"]
#sym_model_2 = ["1.4965678067885388*A*(A - 0.5446711935691861)/(A**1.9931994981605787 + B*(0.48591569505534105*A + B))"]

#sym_model_1 = ["(1.5678438960860446*A - 0.8191137735567157*B + 0.12060885303725202)/(A + 1.6086439977338816)"]
#sym_model_2 = ["0.696521432661004*A*(1.8820636*A - B + 0.24925366)/(A**2.0 + 1.1545916)"]

#sym_model_1 = ["(-0.19963315*B**2.0 + (A - 0.030076656)*(B*(0.5362963 - 0.04223756*A) + 0.029632807))/B"]
#sym_model_2 = ["(A*(B*(0.53688216 - 0.042067148*A) + 0.027411232) - 0.20331025*B**2.0)/B"]

# Exp 6 without LLM
#sym_model_1 = ["(1.514972163506869*A - 0.7797693659069556*B + 0.21280066746534207)/(A + 1.5827394357288105)"]
#sym_model_2 = ["A*((A + 5.448791737565581)/(A + 2.594974411304695 + B/A) - 1.0943524539922598)"]

#sym_model_1 = ["(2.676195220894687*A - 1.1462915643611082*B)/(1.7552053228897333*A + B)"]
#sym_model_2 = ["-0.99793154 + 5.0508704/(B/(A - 0.9838648 + 0.8190936/(A + 0.37306702)) + 2.068912)"]

#sym_model_1 = ["(1.0327506*A + B*(0.254905276794483*A - 0.111864673443144*B - 1.7975747769759) + 1.377472079114*B)/(A + 1.33378966723815*B)"]
#sym_model_2 = ["(1.0458179*A + B*(0.272701277091357*A - 0.0788632525311366*B - 2.11544352108274) + 1.33734366738651*B + 0.420058201594941)/(A + 1.2787538513029*B + 0.40165520364008)"]

# Exp7 withouth LLM
#sym_model_1 = ["1.270341972631794*A*(A - 0.46275992033948893*B)/(A**1.9783680859988153 + B)"]
#sym_model_2 = ["(0.22652011188596446*A - 0.11027636868913883*B)*(B + 4.943967052814847)/(A + B)"]

# Exp 1 with LLM
#sym_model_1 = ["(5.752836485090118*A - 2.603957344354845*B)/(1 + 3.387556245600224*(A**1.006014823342626) + 5.042790917777205*(B**0.42550013494317035))"] #LLM
#sym_model_2 = ["1.2517045815624261 * (A - 1.2055089651831674*B + 0.7719196488954373*(B**0.9441246219617476))/(0.8497191892288849*A + 1.003825847737462)"] #LLM

sym_model_1 = ["(1.1692278613864966*A - 0.4955282082788667*B)/(1 + 0.6978737701408946*(A**0.9985301425238181) + 0.31343148799953047*(B**1.0101464186901707))"] #LLM
sym_model_2 = ["(1.5310890064343432*A-0.6591072096374412*B)/(A+0.580083736876701*B)"] #LLM

# Exp 2 with LLM
#sym_model_1 = ["2.741945726365*(A + 0.48992264/(B*(B - 0.36835518) + 0.26219234/B))/(A + B + 2.2127976) - 0.60090012045916"]
#sym_model_2 = ["2.80843622788371*(A + 0.7760309/(B**2.0 + 0.29415816/B))/(A + B + 2.467053) - 0.611291334704824"]

# Exp 3 with LLM
#sym_model_1 = ["(1.7615102076767533*A - 0.5598369019014515*B - 0.3073739057252064)/(A + B + 0.5773660393830911)"]
#sym_model_2 = ["1.3715144512400745*A/(1.428809590206636+0.5678600002331418*A) - 0.7488815003617653*B/(1.779955709398256+0.34520099795905473*B)"] #LLM

# Exp 4 with LLM
#sym_model_1 = ["(1.5013735677594162*A - 0.8002166141978618*B + 0.2229066542005684)/(A + 1.3561647138700297)"]
#sym_model_2 = ["(1.021476146464876*A - 0.45602403238047556*B)/(1 + 0.6145935652923825*A + 0.1900955418188296*B)"] #LLM

# Perform optimization to find the best experimental conditions.
opt_val, opt_param = Opt_Rout(multistart, number_parameters, lower_bound, upper_bound, to_opt, time, sym_model_1, sym_model_2)
print('Optimal experiment: ', opt_param)