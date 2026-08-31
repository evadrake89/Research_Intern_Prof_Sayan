import numpy as np

m = 1.2
g = 9.81
thrust = 8.5
c = 0.15
y_0 = 100
v_0 = 0
dt = 0.05
sim_time = 15

# t is current time
# state is [y,v]

def drone_dynamics(t, state):

    y_prime = state[1]

    v_prime = thrust/m - g - (c/m)*state[1]*abs(state[1])

    # return [y_prime, v_prime]
    return np.array([y_prime, v_prime])


# state = [y_0, v_0]
state = np.array([y_0, v_0], dtype=np.float64)
# state = [y_0, v_0]
time = 0.0

while(time <= sim_time):
    # state_prime = drone_dynamics(dt, state)
    # state[0] = y_0 + state_prime[1]*dt
    # state[1] = state_prime[0]
    k1 = drone_dynamics(time, state)
    k2 = drone_dynamics(time + dt/2, state + k1*dt/2)
    k3 = drone_dynamics(time + dt/2, state + k2*dt/2)
    k4 = drone_dynamics(time + dt, state + k3*dt)

    state = state + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

    time += dt

print(f"Final State: Altitude = {state[0]:.2f} m, Velocity = {state[1]:.2f} m/s")