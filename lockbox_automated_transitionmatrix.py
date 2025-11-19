import numpy as np 
import random 
import matplotlib.pyplot as plt
import math
#Q-value,eligibility trace, softmax value

Matrix=np.array([
    [[0,0,0],#should be 0,0,0,0
        [0,0,0],
        [0,0,0],
        [0,0,0]],
    [[0,0,0],
        [0,0,0],#1000
        [0,0,0],
        [0,0,0]],
    [[0,0,0],
        [0,0,0],
        [0,0,0],#1100
        [0,0,0]],
    [[0,0,0],
        [0,0,0],
        [0,0,0],
        [0,0,0]],#0100
    [[0,0,0],
        [0,0,0],
        [0,0,0],
        [0,0,0]],#0110
    [[0,0,0],
        [0,0,0],
        [0,0,0],
        [0,0,0]],#1110
    [[0,0,0],
        [0,0,0],
        [0,0,0],
        [0,0,0]],#1010
    [[0,0,0],
        [0,0,0],
        [0,0,0],
        [0,0,0]],#0010
    [[0,0,0],
        [0,0,0],
        [0,0,0],
        [0,0,0]]#1111
    ],dtype=object)

f=0.2
P=np.array([#P[action] #s_vector= 1x8 #actions 8x8
    [[f,1-f,0,0,0,0,0,0,0],
        [1-f,f,0,0,0,0,0,0,0],
        [0,0,f,1-f,0,0,0,0,0],
        [0,0,1-f,f,0,0,0,0,0],
        [0,0,0,0,f,1-f,0,0,0],#noch ein element im vector für finish??
        [0,0,0,0,1-f,f,0,0,0],
        [0,0,0,0,0,0,f,1-f,0],
        [0,0,0,0,0,0,1-f,f,0],
        [0,0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0,0],
        [0,f,1-f,0,0,0,0,0,0],
        [0,1-f,f,0,0,0,0,0,0],
        [0,0,0,1,0,0,0,0,0],
        [0,0,0,0,1,0,0,0,0],
        [0,0,0,0,0,f,1-f,0,0],
        [0,0,0,0,0,1-f,f,0,0],
        [0,0,0,0,0,0,0,1,0],
        [0,0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0,0],
        [0,0,f,0,0,1-f,0,0,0],
        [0,0,0,f,1-f,0,0,0,0],
        [0,0,0,1-f,f,0,0,0,0],
        [0,0,1-f,0,0,f,0,0,0],
        [0,0,0,0,0,0,1,0,0],
        [0,0,0,0,0,0,0,1,0],
        [0,0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0,0],
        [0,0,0,1,0,0,0,0,0],
        [0,0,0,0,f,0,0,0,0],
        [0,0,0,0,0,f,0,0,0],
        [0,0,0,0,0,0,f,0,0],
        [0,0,0,0,0,0,0,f,0],
        [0,0,0,0,1-f,1-f,1-f,1-f,1]],
    ],dtype=object)

simple_P=np.array([#no walk back 5 states including the finish line
    [[f,0,0,0,0,0,0,0,0],
        [1-f,1,0,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,1,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0,0],
        [0,f,0,0,0,0,0,0,0],
        [0,1-f,1,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,1,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0,0],
        [0,0,f,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,1-f,0,0,1,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,f,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,1-f,0,0,1]],
    ],dtype=object)

class Enviroment:
    def __init__(self,Matrix):#lockbox should be in enviroment
        self.s=0
        self.a=0
        self.state=(0,0,0,0)
        self.s_vector=[1,0,0,0,0,0,0,0,0]
        self.solve="no"

    def step(self,s,a):
        reward,next_s=self.transition(s,a)#self.lockbox(s,a)
        return reward,next_s


    def transition(self,s,a):#return reward and if lockbox solved move to next state else stay in current state
        self.s_vector=P[a].dot(self.s_vector)
        skill=random.random()
        if skill<=max(self.s_vector):
            max_index = np.argmax(self.s_vector)
            result = [1 if i == max_index else 0 for i in range(len(self.s_vector))]
            self.s_vector=result
        else:
            #print('fail')
            min_index = np.argmin(self.s_vector[self.s_vector != 0])
            result = [1 if i == self.s_vector[self.s_vector != 0][min_index] else 0 for i in self.s_vector]
            self.s_vector=result
        s=np.argmax(self.s_vector)
        if np.array_equal(self.s_vector, np.array([0, 0, 0, 0, 0, 0, 0, 0, 1])):#(np.any(self.s_vector[-4:] == 1)) and a==3: 
            self.solve="yes"
            return 10,s
        else:
            return 0,s
    
class Agent_class:
    def __init__(self,Matrix,policy):#,policy="eps" or softax...
        self.gamma=0.8
        self.alpha=0.9
        self.algo="td"
        self.s=0
        self.a=0
        self.next_s=0
        self.next_a=0
        self.epsilon=0.1
        self.policy = policy
        self.Q_value=Matrix[self.s][self.a][0]
        self.state=(0,0,0,0)
        self.counter=0
        self.path=[]

    def take_action(self,r):
        self.counter+=1
        if self.policy == "random":
            self.a=random.randrange(4)
        if self.policy == "eps":
            do_random = r < self.epsilon
            if do_random:
                self.a=random.randrange(4)
            else:
                self.a=maxim(Matrix,self.s,self.policy)#env.a->agent.a
        if self.policy == "soft":
            softmax(Matrix,self.s)
            self.a=maxim(Matrix,self.s,self.policy)#env.a->agent.a

    def learn(self,reward,r,s_vector):
        if  self.algo=="qtraining":#ist das monte carlo????
            self.alpha=1
        if self.policy == "random":
            self.next_a=random.randrange(4)
            V_value(reward,self,Matrix[self.next_s][self.next_a][0],Matrix,self.gamma,self.alpha,s_vector)
        if self.policy == "eps":
            do_random = r < self.epsilon
            if do_random:
                self.next_a=random.randrange(4)
            else:
                self.next_a=maxim(Matrix,self.next_s,self.policy)#def V_value(reward,agent,Q,Matrix,gamma,alpha):
            V_value(reward,self,Matrix[self.next_s][self.next_a][0],Matrix,self.gamma,self.alpha,s_vector)
        if self.policy == "soft":
            softmax(Matrix,self.next_s)
            self.next_a=maxim(Matrix,self.next_s,self.policy)
            V_value(reward,self,Matrix[self.next_s][self.next_a][0],Matrix,self.gamma,self.alpha,s_vector)
        if self.algo== "elig_tracing":
            eligibility_update(reward,self,Matrix,self.gamma,self.alpha)
            
optimal_path=[(0,0),(1,1),(2,2),(3,3)]

def main():
    policy="soft"
    r_policy="random"
    agent=Agent_class(Matrix,policy)
    agent.algo="elig_tracing"
    random_agent=Agent_class(Matrix,r_policy)
    enviroment=Enviroment(Matrix)
    random_arr=[]
    result=[]
    gamma=1
    for k in range(9):
        print(f)
        f=0
        gamma-=0.1
        gamma=round(gamma,1)
        alpha=0
        for l in range(9):
            print(f)
            alpha+=0.1
            alpha=round(alpha,1)
            agent.gamma=gamma
            agent.alpha=alpha
            result=[]
            random_arr=[]
            restart(Matrix,enviroment,agent)
            for i in range(100):
                restart(Matrix,enviroment,agent) 
                sequence=[]
                rand_av(enviroment,random_agent,random_arr)
                while(len(sequence)!=15):
                    reset(agent,enviroment,sequence)
                    r=random.random()   
                    
                    agent.take_action(r)
                    reward,agent.next_s=enviroment.step(agent.s,agent.a)#state after actiion variable no class itself
                    agent.learn(reward,r,enviroment.s_vector)

                    agent.path.append((agent.s,agent.a))
                    agent.s=agent.next_s
                result.append(sequence)

            end_result=[]
            for i in range (len(result)):
                temp=[]
                for j in range(len(result[i])):
                    temp.append(len(result[i][j]))
                end_result.append(temp)

            plot_result=[]
            for x in range(len(end_result[0])):
                temp=[]
                for y in range(len(end_result)):
                    temp.append(end_result[y][x])
                plot_result.append(temp)

            print('\n')
            print('\n',str(k*9 + l),'\n','gamma'+str(agent.gamma),'alpha'+str(agent.alpha),'\n')#,plot_result)

            if (gamma==0.9 and alpha==0.2):
                np.savez('biased_stochastic02_softmax_elig.npz',plot_result)
            else:
                with np.load('biased_stochastic02_softmax_elig.npz') as data:  
                    np.savez('biased_stochastic02_softmax_elig.npz', *data.values(), plot_result)

            avr_r=np.mean(random_arr)
            # Calculate mean and standard deviation for each sub-array
            means = [np.mean(arr) for arr in plot_result]
            #print(means.index(means[-1]))
            stds = [np.std(arr) for arr in plot_result]
            min_index = np.argmin(means)
            #append in array so that array with 81 values, save that in npz
            
            # Plotting the means and standard deviations
            plt.figure()
            plt.errorbar(range(len(plot_result)), means, yerr=stds, fmt='o',label='Agent learning rate')
            plt.xlabel('Sub-array index')
            plt.ylabel('steps')
            plt.suptitle('Mean and Standard Deviation ' + agent.policy + ' ' + agent.algo + ' \u03B3:' + str(gamma) + ' \u03B1:' + str(alpha))
            plt.title('Subplot Title')
            plt.axhline(y=4, color='g',label='Optimal path')
            plt.axhline(y=avr_r, color='r',label='Random Agent')
            plt.legend()
            plt.grid()

            plot_title = '/Users/hakantutulmaz/biased_stochastic02_softmax_elig/biased'+agent.policy+'_' + agent.algo+'_gamma_'+ str(gamma) + '_alpha_' + str(alpha)
            plt.savefig(plot_title + '.png')
    plt.show()

            #convergence=(means.index(means[-1]))
    
def rand_av(enviroment,random_agent,random_arr):
    while enviroment.solve=="no":#not(np.array_equal(enviroment.s_vector, np.array([1, 1, 1, 1, 1, 1, 1, 1]))):
            r=random.random()

            random_agent.take_action(r)
            reward,random_agent.next_s=enviroment.step(random_agent.s,random_agent.a)
            random_agent.learn(reward,r,enviroment.s_vector)
       
            random_agent.s=random_agent.next_s
    random_arr.append(random_agent.counter)
    random_agent.counter=0
    restart(Matrix,enviroment,random_agent)

def softmax(Matrix,s):
    tau=1
    Qb=0
    for x in range(4):
        Qb+=math.exp(Matrix[s][x][0]/tau)
    for z in range(4):
        soft_val=Matrix[s][z][2]=float(round((math.exp(Matrix[s][z][0])/tau)/Qb,2))
        #print(soft_val)

def reset(self,env,sequence):
    if  env.solve=="yes":#np.array_equal(env.s_vector, np.array([1, 1, 1, 1, 1, 1, 1, 1])):
        env.solve="no"
        env.s_vector=[1,0,0,0,0,0,0,0,0]
        self.counter=0
        sequence.append(self.path)
        self.path=[]
        self.s=0
        self.next_s=0
        self.a=random.randrange(4)
        self.next_a=random.randrange(4)
        env.state=(0,0,0,0)
        for x in range(8):
                for y in range(4):
                    Matrix[x][y][1]=0

def restart(Matrix,enviroment,agent):#env.state=(0,0,0,0), agent.s=0 agent.a=0
    enviroment.state=(0,0,0,0)
    enviroment.s_vector=[1,0,0,0,0,0,0,0,0]
    agent.s=0
    agent.next_s=0
    enviroment.solve="no"
    for x in range(8):
        for y in range(4):
            Matrix[x][y][0]=0
            #Matrix[x][3][0]=1
            Matrix[x][y][1]=0
            Matrix[x][y][2]=0

def V_value(reward,agent,Q,Matrix,gamma,alpha,s_vector):
    Q_current=Matrix[agent.s][agent.a][0]
    error=(reward+(gamma*Q)-Q_current)
    #V=Q_current+alpha*(reward+(gamma*Q)-Q_current)
    V=Q_current+alpha*error
    Vs=float(round(V,5)) 
    if (np.any(s_vector[-4:] == 1)) and agent.a==3 :
        Vs=reward
    if Vs>Matrix[agent.s][agent.a][0]:
        Matrix[agent.s][agent.a][0]=Vs
   
                
def eligibility_update(reward,agent,Matrix,gamma,alpha):
    Q_eligibility=float(Matrix[agent.s][agent.a][0])
    lamb=0.2
    for x in range(8):
        for y in range(4):
            Matrix[x][y][1]=0
    for s in range (8):
        for a in range (4):
            Matrix[s][a][1]*=lamb*gamma
            if (s,a) in agent.path:
                Matrix[s][a][1]+=1
                #print(Matrix[s][a][1])
            Q_current=Matrix[s][a][0]
            td_error=reward+(gamma*Q_eligibility)-Q_current

            V=Q_current+alpha*td_error*Matrix[s][a][1]
            #V=Q_current+alpha*(reward+(gamma*Q_eligibility)-Q_current)*gamma*lamb*Matrix[s][a][1]
            Matrix[s][a][0]=float(round(V,3))
        

def maxim(Matrix,s,policy):
    temp=[]
    max_a=0
    maxi=0
    if policy=="soft":
        for x in range(4):#choose max action
            if maxi<Matrix[s][x][2]:
                maxi=Matrix[s][x][2]
                max_a=x
        for x in range(4):
            if Matrix[s][x][2]==maxi:
                temp.append([Matrix[s][x][2],x])
        if len(temp)>1:
            y=random.choice(temp)
            max_a=y[1]
        return max_a
    else:
        for x in range(4):#choose max action
            if maxi<Matrix[s][x][0]:
                maxi=Matrix[s][x][0]
                max_a=x
        for x in range(4):
            if Matrix[s][x][0]==maxi:
                temp.append([Matrix[s][x][0],x])
        if len(temp)>1:
            y=random.choice(temp)
            max_a=y[1]
        return max_a
main()