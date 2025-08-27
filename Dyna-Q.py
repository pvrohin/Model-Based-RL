import numpy as np
import matplotlib.pyplot as plt


# Model based RL with Tabular Dyna-Q for finding shortes path in a grid world
# The agent is given a world with rewards and obstacles
# The agent is given a start state and a goal state
# The agent is given a set of actions it can take which are four actions, up, down, right, and left
# The transition model is deterministic and takes the agent to the next state 
# with 100% probability except when the agent hits the wall in which case it stays in the same state
# Reward is zero on all transitions to states, except those into the goal state, on which it is +1
# The agent is given a discount factor of 0.95
# The start position is (2,0) and the goal is (0,9)

###### Algorithm ######
# Initialize Q(s, a) and Model(s, a) for all s in S and a in A(s)
# Loop forever:
# (a) S <- current (nonterminal) state
# (b) A <- epsilon-greedy(S, Q)
# (c) Take action A; observe resultant reward, R, and state, S'
# (d) Q(S, A) <- Q(S, A) + alpha(R + gamma*max(Q(S', a)) - Q(S, A))
# (e) Model(S, A) <- R, S'
# (f) Loop for k = 1 to K:
# (f1) S' <- random state in Model(S, A)
# (f2) A' <- random action in Model(S, A)
# (f3) R',S' <- Model(S', A')
# (f4) Q(S', A') <- Q(S', A') + alpha(R' + gamma*max(Q(S', a)) - Q(S', A'))
#######################

# Creating the world and rewards
World = np.array([[0,0,0,0,0,0,0,1,0],
				  [0,0,1,0,0,0,0,1,0],
				  [0,0,1,0,0,0,0,1,0],
				  [0,0,1,0,0,0,0,0,0],
                  [0,0,0,0,0,1,0,0,0],
                  [0,0,0,0,0,0,0,0,0]])

rewards = np.zeros((6,9))

states = np.zeros((6,9,2),dtype=np.int16)

rewards[0][8] = 1

for i in range(World.shape[0]):
    for j in range(World.shape[1]):

        states[i][j][0] = i
        states[i][j][1] = j

states = np.reshape(states,(6*9,2)) # flattening for ease of parsing

# Initializing Q(s,a). At edges actions possible are appropriately trimmed

def generate_Q():

    Q = {} # Q(s,a) table

    for state in states:
        actions = [[1,0],[-1,0],[0,1],[0,-1]]

        if(state[0] == 0):
            if(state[1]>0 and state[1]<8):
                actions = [[1,0],[0,1],[0,-1]]
            elif(state[1]==0):
                actions = [[1,0],[0,1]]
            elif(state[1]==8):
                actions = [[1,0],[0,-1]]
        elif(state[0]==5):
            if(state[1]>0 and state[1]<8):
                actions = [[-1,0],[0,1],[0,-1]]
            elif(state[1]==0):
                actions = [[-1,0],[0,1]]
            elif(state[1]==8):
                actions = [[-1,0],[0,-1]]
        elif(state[1] == 0):
            actions = [[1,0],[-1,0],[0,1]]
        elif(state[1] == 8):
            actions = [[1,0],[-1,0],[0,-1]]

        for action in actions:
            Q[(state[0],state[1],action[0],action[1])] = 0

    return Q

Q = generate_Q()


# Initializing Model(s,a)
def generate_M():

    M = {} # Model(s,a) table

    for state in states:
        actions = [[1,0],[-1,0],[0,1],[0,-1]]

        if(state[0] == 0):
            if(state[1]>0 and state[1]<8):
                actions = [[1,0],[0,1],[0,-1]]
            elif(state[1]==0):
                actions = [[1,0],[0,1]]
            elif(state[1]==8):
                actions = [[1,0],[0,-1]]
        elif(state[0]==5):
            if(state[1]>0 and state[1]<8):
                actions = [[-1,0],[0,1],[0,-1]]
            elif(state[1]==0):
                actions = [[-1,0],[0,1]]
            elif(state[1]==8):
                actions = [[-1,0],[0,-1]]
        elif(state[1] == 0):
            actions = [[1,0],[-1,0],[0,1]]
        elif(state[1] == 8):
            actions = [[1,0],[-1,0],[0,-1]]

        for action in actions:

            if(World[state[0]+action[0]][state[1]+action[1]] == 1):
                next_state = state
            else:
                next_state = [state[0]+action[0],state[1]+action[1]]
            M[(state[0],state[1],action[0],action[1])] = (0,(next_state[0],next_state[1]))

    return M

M = generate_M()

# Function to get epsilon greedy action
def get_action(state,epsilon):
    actions = [[1,0],[-1,0],[0,1],[0,-1]]

# If on edges, trim actions
    if(state[0] == 0):
        if(state[1]>0 and state[1]<8):
            actions = [[1,0],[0,1],[0,-1]]
        elif(state[1]==0):
            actions = [[1,0],[0,1]]
        elif(state[1]==8):
            actions = [[1,0],[0,-1]]
    elif(state[0]==5):
        if(state[1]>0 and state[1]<8):
            actions = [[-1,0],[0,1],[0,-1]]
        elif(state[1]==0):
            actions = [[-1,0],[0,1]]
        elif(state[1]==8):
            actions = [[-1,0],[0,-1]]
    elif(state[1] == 0):
        actions = [[1,0],[-1,0],[0,1]]
    elif(state[1] == 8):
        actions = [[1,0],[-1,0],[0,-1]]

    if(np.random.random() < epsilon):
        return actions[np.random.randint(0,len(actions))]
    else:
        max_val = -float('inf')
        max_actions = []
        for action in actions:
            if(Q[(state[0],state[1],action[0],action[1])] > max_val):
                max_val = Q[(state[0],state[1],action[0],action[1])]
                max_actions = []
                max_actions.append(action)
            elif(Q[(state[0],state[1],action[0],action[1])] == max_val):
                max_actions.append(action)
        
        return max_actions[np.random.randint(0,len(max_actions))]
    

def get_random_action(state):
    actions = [[1,0],[-1,0],[0,1],[0,-1]]
# If on edges, trim actions
    if(state[0] == 0):
        if(state[1]>0 and state[1]<8):
            actions = [[1,0],[0,1],[0,-1]]
        elif(state[1]==0):
            actions = [[1,0],[0,1]]
        elif(state[1]==8):
            actions = [[1,0],[0,-1]]
    elif(state[0]==5):
        if(state[1]>0 and state[1]<8):
            actions = [[-1,0],[0,1],[0,-1]]
        elif(state[1]==0):
            actions = [[-1,0],[0,1]]
        elif(state[1]==8):
            actions = [[-1,0],[0,-1]]
    elif(state[1] == 0):
        actions = [[1,0],[-1,0],[0,1]]
    elif(state[1] == 8):
        actions = [[1,0],[-1,0],[0,-1]]


    return actions[np.random.randint(0,len(actions))]

    
def max_Q_value(state):
    actions = [[1,0],[-1,0],[0,1],[0,-1]]

# If on edges, trim actions
    if(state[0] == 0):
        if(state[1]>0 and state[1]<8):
            actions = [[1,0],[0,1],[0,-1]]
        elif(state[1]==0):
            actions = [[1,0],[0,1]]
        elif(state[1]==8):
            actions = [[1,0],[0,-1]]
    elif(state[0]==5):
        if(state[1]>0 and state[1]<8):
            actions = [[-1,0],[0,1],[0,-1]]
        elif(state[1]==0):
            actions = [[-1,0],[0,1]]
        elif(state[1]==8):
            actions = [[-1,0],[0,-1]]
    elif (state[1] == 0):
        actions = [[1,0],[-1,0],[0,1]]
    elif(state[1] == 8):
        actions = [[1,0],[-1,0],[0,-1]]

    max_val = -float('inf')

    for action in actions:
        if(Q[(state[0],state[1],action[0],action[1])] > max_val):
            max_val = Q[(state[0],state[1],action[0],action[1])]
            max_action = action

    return max_val

random_previous_observed_states = []

# Hyperparameters
alpha = 0.1
gamma = 0.95
epsilon = 0.1
num_episodes = 50
planning_steps_list = [0,5,50]
steps_per_episode_vs_episode_planning_steps = []
average_over_loops = 30

# Training

for planning_steps in planning_steps_list:
    np.random.seed(10)
    steps_per_episode_vs_episode = np.zeros((num_episodes-1))
    for loop in range(average_over_loops):
        for episode in range(num_episodes):

            state = [2,0] # Start state #step (a)
            step_num = 0
            
            while(state != [0,8]):
                random_previous_observed_states.append(state)
                step_num += 1
                action = get_action(state,epsilon) #step (b)

                #step (c)
                if(World[state[0]+action[0]][state[1]+action[1]] == 1):
                    next_state = state
                else:
                    next_state = [state[0]+action[0],state[1]+action[1]]
                
                reward = rewards[next_state[0]][next_state[1]] #step (c)

                Q[(state[0],state[1],action[0],action[1])] = Q[(state[0],state[1],action[0],action[1])] + alpha*(reward + gamma*max_Q_value(next_state) - Q[(state[0],state[1],action[0],action[1])]) #step (d)

                M[(state[0],state[1],action[0],action[1])] = (reward,(next_state[0],next_state[1])) #step (e)

                for i in range(planning_steps): #step (f)
                    random_state = random_previous_observed_states[np.random.randint(0,len(random_previous_observed_states))]
                    random_action = get_random_action(random_state)
                    random_reward = M[(random_state[0],random_state[1],random_action[0],random_action[1])][0]
                    random_next_state = M[(random_state[0],random_state[1],random_action[0],random_action[1])][1]
                    Q[(random_state[0],random_state[1],random_action[0],random_action[1])] = Q[(random_state[0],random_state[1],random_action[0],random_action[1])] + alpha*(random_reward + gamma*max_Q_value(random_next_state) - Q[(random_state[0],random_state[1],random_action[0],random_action[1])])
                
                state = next_state #step (a)

            if episode >= 1:
                steps_per_episode_vs_episode[episode-1] += step_num/average_over_loops
        
        Q = generate_Q()
        M = generate_M()

    steps_per_episode_vs_episode_planning_steps.append(steps_per_episode_vs_episode)



# Plotting
x = np.arange(2,num_episodes+1)
print(len(steps_per_episode_vs_episode_planning_steps))
for i in range(len(planning_steps_list)):
    plt.plot(x,steps_per_episode_vs_episode_planning_steps[i],label = 'Planning steps: '+str(planning_steps_list[i]))


y_ticks = np.arange(0, 801, 100)
y_ticks[0] = np.min(steps_per_episode_vs_episode_planning_steps)
y_tick_labels = [str(int(y)) for y in y_ticks]

x_ticks = np.arange(0, 51, 10)
x_ticks[0] = 2
x_tick_labels = [str(int(x)) for x in x_ticks]

plt.legend()
plt.xlabel('Episode')
plt.xticks(x_ticks, x_tick_labels)
plt.ylabel('Steps per episode')
plt.yticks(y_ticks, y_tick_labels)
plt.title('Steps per episode vs Episode for different planning steps')
plt.show()










