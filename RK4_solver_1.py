import numpy as np
import matplotlib.pyplot as plt

m = 1
k = 4
c = 2
omega = 2.5
a = 0

dt = 0.01
sim_time = 15.0


def dynamics(t, state):
    x_prime = state[1]
    v_prime = (a/m)*np.sin(omega*t) - (k/m)*state[0] - (c/m)*state[1]
    return np.array([x_prime, v_prime])

state = np.array([10.0, 0.0], dtype=np.float64)

time = 0.0

t_log = []
x_log = []
v_log = []

while(time <= sim_time):
    t_log.append(time)
    x_log.append(state[0])
    v_log.append(state[1])

    k1 = dynamics(time, state)
    k2 = dynamics(time + dt/2, state + k1*dt/2)
    k3 = dynamics(time + dt/2, state + k2*dt/2)
    k4 = dynamics(time + dt, state + k3*dt)

    state = state + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

    

    time += dt

plt.figure(figsize=(12, 9))
plt.subplot(3, 1, 1)
plt.plot(t_log, x_log, label='Position (x)', color='blue')
plt.title('Position vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Position (m)')
plt.grid()
plt.subplot(3, 1, 2)
plt.plot(t_log, v_log, label='Velocity (v)', color='orange')
plt.title('Velocity vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Velocity (m/s)')
plt.grid()
plt.subplot(3, 1, 3)
plt.plot(x_log, v_log, label='Phase Space', color='red')
plt.title('Velocity vs Position (Phase Space)')
plt.xlabel('Position (m)')
plt.ylabel('Velocity (m/s)')
plt.grid()
plt.tight_layout()
plt.show()

