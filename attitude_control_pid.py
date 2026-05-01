# Stabilize the spacecraft to a target attitude using a PID controller.
# The spacecraft starts tilted and with some amount of angular velocity, and the PID should
# drive all three angles to the setpoint and hold them there to stabilize the spacecraft.

import csv
import numpy as np
import matplotlib.pyplot as plt

# class that determines how every controler should be structured
class Controller: # OOP with objects and classes
    def __init__(self, name):
        self.name = name  # stores the name of the controller
    # any controller used in the simulation must have a compute_torque() method
    def compute_torque(self, state, setpoint):
        # if a subclass doesn't implement compute_torque, it raises an error
        raise NotImplementedError(f"{self.name}.compute_torque() not implemented.")

# class that simulates the rigid body dynamics of a spacecraft (in this case, the artemis ii crew module)
class RigidBody:
    def __init__(self, inertia, initial_state):
        self.inertia = inertia  # 2d grid (3x3 matrix) of inertia values in kg·m^2
        self.state = np.array(initial_state, dtype=float)  # [phi, theta, psi, wx, wy, wz]

    def update(self, torques, dt):
        angles = self.state[0:3] # extract current angles [phi, theta, psi] in radians
        omega = self.state[3:6] # extract current angular velocities [wx, wy, wz] in rad/s

        # gyroscopic term is a physical term required to accurately model the rigid body
        # this is what makes a spinning body naturally resist changes to its rotation axis
        gyroscopic = np.cross(omega, self.inertia @ omega) # omega x I * omega; @ is matrix multiplication

        # Euler's rotational equation: I x alpha = tau - omega x (I*omega)
        # np.linalg.solve is equivalent to multiplying by the inverse of the inertia matrix
        # solves the Ax = b linear equation for x, where x is alpha (angular acceleration)
        alpha = np.linalg.solve(self.inertia, torques - gyroscopic)

        self.state[0:3] = angles + omega  * dt  # update angles
        self.state[3:6] = omega  + alpha  * dt  # update angular velocity

# PID controller implementation

# PID stands for proportional, integral, derivative
# kp (proportional term): reacts to how far off the spacecraft is from the setpoint (main way of correcting error)
# ki (integral term): reacts to how long the spacecraft has been off the setpoint (prevents steady-state error)
# kd (derivative term): reacts to how fast the spacecraft is approaching the setpoint (prevents overshoot)

class PIDController(Controller):

    def __init__(self, kp, ki, kd, dt, max_integral=14000):
    # kp, ki, kd are each 3 item lists for roll, pitch, yaw axes
    # dt is the timestepneeded for integral and derivative
    # max_integral is the max amount of the sum of errors that the integral error can accumulate to prevent windup (ensures stability)
        super().__init__(name="PID") # OOP with inheritance (calls the Controller class)
        self.kp = np.array(kp)
        self.ki = np.array(ki)
        self.kd = np.array(kd)
        self.dt = dt
        self.max_integral = max_integral
        # these accumulate across timesteps
        # used np.zeros(3) to create a 3 element array that will be updated with the integral and previous error for each axis
        self.integral_error = np.zeros(3)
        self.prev_error = np.zeros(3)

    def compute_torque(self, state, setpoint):
        # Calculate torques in each axis (Tx, Ty, Tz) to drive state toward setpoint
        # Setpoint is the desired angles [phi_d, theta_d, psi_d] in radians
        current_angles = state[0:3]
        setpoint = np.array(setpoint)

        error = setpoint - current_angles

        # Integral: sum of errors over time (with anti-windup limit mentioned earlier)
        self.integral_error += error * self.dt
        self.integral_error = np.clip(self.integral_error, -self.max_integral, self.max_integral) # implementation of the anti-windup limit

        # rate of change of error (derivative)
        d_error = (error - self.prev_error) / self.dt

        # PID output
        torque = (self.kp * error + self.ki * self.integral_error + self.kd * d_error)

        self.prev_error = error.copy() # updates current error for next timestep's derivative calculation
        return torque

    # clears error before each run
    # def reset(self):
    #     self.integral_error = np.zeros(3)
    #     self.prev_error = np.zeros(3)

# read/write configuration file and results
# reads the config file for parameters, ignoring blank lines and comments
def load_config(filepath):
    configuration = {}
    try: # debugging, try/except, and assertions
        with open(filepath, "r") as f:
            line_number = 0
            for line in f:
                line_number += 1
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line: # ensures there is key = value
                    print(f"Error in line {line_number}: skipping '{line}'")
                    continue
                # splits the line into key and value pairs
                parts = line.split("=")
                key   = parts[0].strip()
                value = parts[1].strip()
                try:
                    configuration[key.strip()] = float(value.strip())
                except ValueError:
                    print(f"Error in line {line_number}: cannot read '{value}' as a number")
        assert "duration" in configuration and "dt" in configuration, "configuration missing duration and/or dt" 
        # makes sure that the .txt file has the required parameters
        print(f"Parameters loaded from {filepath}\n")
        return configuration
    except FileNotFoundError:
        print(f"configuration file '{filepath}' not found.")
        return {}
        # dictionaries & lists

# initialization of simulation parameters
configuration = load_config("configuration.txt")
dt = configuration.get("dt", 0.01) # defaults to 0.01 seconds if missing
duration = configuration.get("duration", 60.0) # defaults to 60 seconds if missing

# start at a random initial state with some arbitrary angles and angular velocity
initial_state = [
    np.radians(30.0), # phi: 30 roll
    np.radians(-20.0), # theta: -20 degree pitch
    np.radians(15.0), # psi: 15 degree yaw
    0.2, -0.1, 0.05] # angular velocities (rad/s)

# this is the target where all angles equal 0
setpoint = [0.0, 0.0, 0.0]

## PID controller 

inertia = [[14500, 0, 0], 
           [0, 26200, 0], 
           [0, 0, 26200]] # 2d grid of inertia values for each axis
# represents a 2 dimension tensor of inertia values for roll, pitch, and yaw axes
# dictionaries & lists

# 2d grid indexing
I_roll = inertia[0][0]
I_pitch = inertia[1][1]
I_yaw = inertia[2][2]
# these are estimations based off of nasa's artemis ii's crew module specs
# https://www.nasa.gov/wp-content/uploads/2026/01/a2-reference-guide-012825.pdf (pg. 128)

# physical parameters for tuning the PID controller
wn = 0.35  # natural frequency (rad/s)
zeta = 1.2  # damping ratio 

# the proportional, integral, and derivative gains of the pid controller
# these values need to be tuned by the user either manually or analytically
# these were calculated analytically using physical parameters and finetuned manually
kp = [wn**2 * I_roll, wn**2 * I_pitch, wn**2 * I_yaw] # analytically calculated
ki = [1.5, 2.5, 3] # finetuned with trial and error
kd = [2*zeta*wn * I_roll, 2*zeta*wn * I_pitch, 2*zeta*wn * I_yaw] # analytically calculated

# the formulas i used were derived from a controls engineering textbook (cannot link unforunately)

# start the simulation with the rigid body (artemis ii) and PID controller
body = RigidBody(inertia=inertia, initial_state=initial_state)
controller = PIDController(kp=kp, ki=ki, kd=kd, dt=dt)

## loop to run the simulation and log data for plotting

times = []
rolls = []
pitches = []
yaws = []
Tx_log = []
Ty_log = []
Tz_log = []
history = []

t = 0.0
step = 0
while t <= duration:
    t += dt
    step += 1
    angles_deg = np.degrees(body.state[0:3]) # get current angles in degrees for plotting
    times.append(t)
    rolls.append(angles_deg[0])
    pitches.append(angles_deg[1])
    yaws.append(angles_deg[2])

    # call compute_torque to get torquse from the PID controller based on current state
    torques = controller.compute_torque(body.state, setpoint) 

    # physical limit on the torques that can be applied by the thrusters to prevent unrealistic values
    # 700 newtons per thruster x 2 thrusters in each direction x 2.5 m moment arm (from nasa artemis ii ref. guide linked above)
    torques = np.clip(torques, -3500, 3500)

    # log the torques for plotting
    Tx_log.append(torques[0])
    Ty_log.append(torques[1])
    Tz_log.append(torques[2])

    # adds the current values to the history list
    history.append({
    "time": round(t, 3),
    "phi_deg": round(angles_deg[0], 3),
    "theta_deg": round(angles_deg[1], 3),
    "psi_deg":round(angles_deg[2], 3),
    "wx": round(body.state[3], 3),
    "wy": round(body.state[4], 3),
    "wz": round(body.state[5], 3),
    "Tx": round(float(torques[0]), 3),
    "Ty": round(float(torques[1]), 3),
    "Tz": round(float(torques[2]), 3),
})
    body.update(torques=torques, dt=dt) # called update function to update the rigid body's state

# final output and saving results to csv
print(f"Final angles: {np.degrees(body.state[0:3]).round(3)} deg\n")

# saves the results to a csv file for potential analysis or plotting in other tools (e.g. matlab, excel)
def save_results(history, filepath):
    with open(filepath, "w", newline="") as f: # write mode
        writer = csv.DictWriter(f, fieldnames=history[0].keys()) # takes the keys from the first row of history to use as column headers
        writer.writeheader()
        writer.writerows(history)
    print(f"Results saved to '{filepath}'.")
results = save_results(history, "results.csv")

# loads results from a csv file
def load_results(filepath):
    with open(filepath, "r", newline="") as f:
        data = []
        for row in csv.DictReader(f):
            data.append(row)
    return data
reloaded = load_results("results.csv")

# plotting

# create a figure with 3 subplots sharing the same x-axis (time)
fig, axes = plt.subplots(3, 1, sharex=True)
fig.suptitle("3-Axis PID Attitude Control")  # main title across all subplots

# convert setpoint from radians to degrees for the plot
setpoint_deg = np.degrees(setpoint)

# each tuple has this format (subplot, data, setpoint, label, color)
# don't have to repeat the same code for each subplot
plot_data = [
    (axes[0], rolls, setpoint_deg[0], "Roll φ", "tab:red"),
    (axes[1], pitches, setpoint_deg[1], "Pitch θ", "tab:green"),
    (axes[2], yaws, setpoint_deg[2], "Yaw ψ", "tab:blue"),
]
# tuples & lists

# loop through each axis and apply the same formatting to all three subplots
for ax, data, sp, label, color in plot_data:
    ax.plot(times, data, color=color, linewidth=1.5, label=label)  # plot the angle over time
    ax.axhline(sp, color="black", linestyle="--", linewidth=1, label="Setpoint")  # horizontal setpoint/target line
    ax.set_ylabel(f"{label} (deg)")  # y-axis label
    ax.legend(loc="right")  # show legend on the right
    ax.grid(True, alpha=0.4)  # reduce the opacity of the grid

axes[2].set_xlabel("Time (s)")  # only the bottom subplot needs the x-axis label (sharex=True)
plt.tight_layout()  # adjust spacing
plt.savefig("tuned_attitude_pid.png", dpi=300)  # dpi = 300 saves at high resolution for presentation
plt.show()  # display the plot

# second figure, control torques applied by the RCS thrusters over time
fig2, ax2 = plt.subplots()
ax2.plot(times, Tx_log, label="Tx (roll)",  color="tab:red") # roll torque
ax2.plot(times, Ty_log, label="Ty (pitch)", color="tab:green") # pitch torque
ax2.plot(times, Tz_log, label="Tz (yaw)",   color="tab:blue") # yaw torque
ax2.axhline(3500, color="gray", linestyle=":", linewidth=1, label="Thruster Limits")  # upper thruster limit
ax2.axhline(-3500, color="gray", linestyle=":", linewidth=1) # lower thruster limit
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Torque (N·m)")
ax2.set_title("Control Torques")
ax2.legend()
ax2.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("tuned_torque_pid.png", dpi=300)
plt.show()  # display the plot