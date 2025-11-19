import numpy as np 
import random 
import matplotlib.pyplot as plt
import math
#Q-value,state of enviroment, softmax value
Matrix=np.array([
    [[0,(0,0,0,0),0],#should be 0,0,0,0
        [0,(0,0,0,0),0],
        [0,(0,0,0,0),0],
        [0,(0,0,0,0),0]],
    [[0,(1,0,0,0),0],
        [0,(1,0,0,0),0],#1000
        [0,(1,0,0,0),0],
        [0,(1,0,0,0),0]],
    [[0,(1,1,0,0),0],
        [0,(1,1,0,0),0],
        [0,(1,1,0,0),0],#1100
        [0,(1,1,0,0),0]],  
    [[0,(1,1,1,0),0],
        [0,(1,1,1,0),0],
        [0,(1,1,1,0),0],
        [0,(1,1,1,0),0]]#1110
    ],dtype=object)

P=np.array([#P[action] #s_vector= 1x8 #actions 8x8
    [[0,1,0,0,0,0,0,0],
        [1,0,0,0,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,1,0,0,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,0,1,0,0,0],
        [0,0,0,0,0,0,0,1],
        [0,0,0,0,0,0,1,0]],
    [[1,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,0,0,1,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,0,0,0,1,0],
        [0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,0,0,1,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,0,0,0,1,0],
        [0,0,0,0,0,0,0,1]],
    [[1,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,0,0,1,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,0,0,0,1,0],
        [0,0,0,0,0,0,0,1]],
    ],dtype=object)
s_vector=[1,0,0,0,0,0,0,0]
#random ad average of that
#transition matrix
#same revisiting a state -> unsolve state
#learning rate
#eligiblity trace 
class Enviroment:
    def __init__(self,Matrix):#lockbox should be in enviroment
        self.s=0
        self.a=0
        self.state=(0,0,0,0)

    def step(self,s,a):
        self.state=Matrix[s][a][1]
        reward,next_s=self.transition(s,a)#self.lockbox(s,a)
        return reward,next_s
    
    def transition(self,s,a):#return reward and if lockbox solved move to next state else stay in current state
        if(self.state==(0,0,0,0) and s==0 and a==0):#if (enviroment.state==(0,0,0,0) and s,a==0,0):
            self.state=(1,0,0,0)
            s=1
            return 0,s
        if(self.state==(1,0,0,0) and s==1 and a==1):
            self.state=(1,1,0,0)
            s=2
            return 0,s
        if(self.state==(1,1,0,0) and s==2 and a==2):
            self.state=(1,1,1,0)
            s=3
            return 0,s
        if(self.state==(1,1,1,0) and s==3 and a==3):
            self.state=(1,1,1,1)
            return 10,s
        else:
            return 0,s
    

class Agent_class:
    def __init__(self,Matrix,policy):#,policy="eps" or softax...
        self.gamma=0.9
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
                self.a=maxim(Matrix,self.s)#env.a->agent.a
        if self.policy == "soft":
            softmax(Matrix,self.s)
            self.a=maxim(Matrix,self.s)#env.a->agent.a

    def learn(self,reward,r,state):
        if self.algo=="td":
            self.alpha=0.1
        if  self.algo=="qtraining":
            self.alpha=1
        if self.policy == "random":
            self.next_a=random.randrange(4)
            V_value(reward,self,Matrix[self.next_s][self.next_a][0],Matrix,state,self.gamma,self.alpha)
        if self.policy == "eps":
            do_random = r < self.epsilon
            if do_random:
                self.next_a=random.randrange(4)
            else:
                self.next_a=maxim(Matrix,self.next_s)
            V_value(reward,self,Matrix[self.next_s][self.next_a][0],Matrix,state,self.gamma,self.alpha)
        if self.policy == "soft":
            softmax(Matrix,self.next_s)
            self.next_a=maxim(Matrix,self.next_s)
            V_value(reward,self,Matrix[self.next_s][self.next_a][0],Matrix,state,self.gamma,self.alpha)
   
optimal_path=[(0,0),(1,1),(2,2),(3,3)]

def main():
    policy="soft"
    r_policy="random"
    agent=Agent_class(Matrix,policy)
    agent.algo="qtraining"
    random_agent=Agent_class(Matrix,r_policy)
    enviroment=Enviroment(Matrix)
    random_arr=[]
    result=[]

    for i in range(100):
        restart(Matrix,enviroment,agent)
        sequence=[]
        rand_av(enviroment,random_agent,random_arr)
        while(len(sequence)!=10):
            reset(agent,enviroment,sequence)
            r=random.random()
    
            agent.take_action(r)
            reward,agent.next_s=enviroment.step(agent.s,agent.a)#state after actiion variable no class itself
            agent.learn(reward,r,enviroment.state)

            agent.path.append((agent.s,agent.a))
            print(agent.path,agent.counter)
            #print(enviroment.state)
            agent.s=agent.next_s
        result.append(sequence)
        print(Matrix)
    print(random_arr)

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

    #np.savez('notensor',plot_result,'epsgreed_td_alpha09')
    avr_r=np.mean(random_arr)
    #print(avr_r)
    # Calculate mean and standard deviation for each sub-array
    means = [np.mean(arr) for arr in plot_result]
    stds = [np.std(arr) for arr in plot_result]
    # Plotting the means and standard deviations
    plt.errorbar(range(len(plot_result)), means, yerr=stds, fmt='o')
    plt.xlabel('Sub-array index')
    plt.ylabel('steps')
    plt.title('Mean and Standard Deviation of Algo'+' policy:' + agent.policy+' algorithm: '+agent.algo +' learning rate:1')
    plt.axhline(y=4, color='g')
    plt.axhline(y=avr_r, color='r')
    plt.grid()
    plt.show()

def rand_av(enviroment,random_agent,random_arr):
    while(enviroment.state!=(1,1,1,1)):
            r=random.random()
            random_agent.take_action(r)
            reward,random_agent.next_s=enviroment.step(random_agent.s,random_agent.a)
            random_agent.learn(reward,r,enviroment.state)
            print(random_agent.counter)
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
        Matrix[s][z][2]=float(round((math.exp(Matrix[s][z][0])/tau)/Qb,2))

def reset(self,env,sequence):
    if  env.state==(1,1,1,1):#Matrix[3][3][1]==1:#new path when  
        self.counter=0
        sequence.append(self.path)
        self.path=[]
        self.s=0
        self.next_s=0
        self.a=random.randrange(4)
        self.next_a=random.randrange(4)
        env.state=(0,0,0,0)

def restart(Matrix,enviroment,agent):#env.state=(0,0,0,0), agent.s=0 agent.a=0
    enviroment.state=(0,0,0,0)
    agent.s=0
    agent.next_s=0
    for x in range(4):
        for y in range(4):
            Matrix[x][y][0]=0

def V_value(reward,agent,Q,Matrix,state,gamma,alpha):
    Q_current=Matrix[agent.s][agent.a][0]
    V= Q_current+alpha*(reward+(gamma**agent.counter)*(Q)-Q_current)
    Vs=float(round(V,5))
    if Vs>Matrix[agent.s][agent.a][0]:
        Matrix[agent.s][agent.a][0]=Vs
    if(state==(1,1,1,1)and agent.s==agent.a==3):
         Matrix[agent.s][agent.a][0]=reward

def maxim(Matrix,s):
    temp=[]
    max_a=0
    maxi=0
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