import numpy as np
import matplotlib.pyplot as plt


class ExponentialIntegrateAndFire:
    """Exponential integrate-and-fire (EIF) neuron model.

    This model extends the leaky integrate-and-fire neuron with an exponential spike-generating term.
    It is commonly used in computational neuroscience to capture the sharp voltage acceleration
    near threshold while keeping a simple dynamical system.
    """

    def __init__(
        self,
        C=200.0,
        g_L=10.0,
        E_L=-70.0,
        V_T=-50.0,
        Delta_T=2.0,
        V_reset=-65.0,
        V_th=-40.0,
        I_e=0.0,
        dt=0.1,
    ):
        self.C = C
        self.g_L = g_L
        self.E_L = E_L
        self.V_T = V_T
        self.Delta_T = Delta_T
        self.V_reset = V_reset
        self.V_th = V_th
        self.I_e = I_e
        self.dt = dt
        self.reset()

    def reset(self):
        self.V = self.E_L
        self.t = 0.0
        self.spike_times = []
        self.voltage_trace = [self.V]
        self.time = [self.t]

    def dV_dt(self, V, I):
        exponential_term = self.g_L * self.Delta_T * np.exp((V - self.V_T) / self.Delta_T)
        leak_term = -self.g_L * (V - self.E_L)
        return (leak_term + exponential_term + I) / self.C

    def step(self, I_ext=None):
        if I_ext is None:
            I_ext = self.I_e

        dV = self.dV_dt(self.V, I_ext)
        self.V += self.dt * dV
        self.t += self.dt

        if self.V >= self.V_th:
            self.spike_times.append(self.t)
            self.V = self.V_reset

        self.voltage_trace.append(self.V)
        self.time.append(self.t)

    def simulate(self, duration_ms, input_current=None):
        self.reset()
        n_steps = int(np.ceil(duration_ms / self.dt))
        if input_current is None:
            input_current = np.full(n_steps, self.I_e)

        if len(input_current) != n_steps:
            raise ValueError(
                f"input_current length must be {n_steps}, got {len(input_current)}"
            )

        for I in input_current:
            self.step(I_ext=I)

        return np.array(self.time), np.array(self.voltage_trace), np.array(self.spike_times)


def example_simulation():
    duration = 200.0
    dt = 0.1
    n_steps = int(duration / dt)
    t = np.arange(n_steps) * dt

    # tonic current with a small noisy fluctuation
    I0 = 250.0
    input_current = I0 + 40.0 * np.random.normal(size=n_steps)

    neuron = ExponentialIntegrateAndFire(
        C=200.0,
        g_L=10.0,
        E_L=-70.0,
        V_T=-50.0,
        Delta_T=2.0,
        V_reset=-65.0,
        V_th=-40.0,
        I_e=0.0,
        dt=dt,
    )

    time, voltage, spikes = neuron.simulate(duration, input_current=input_current)

    plt.figure(figsize=(10, 4))
    plt.plot(time, voltage, label="Membrane voltage (mV)")
    plt.scatter(spikes, np.full_like(spikes, neuron.V_th), color="red", marker="|", s=100, label="Spikes")
    plt.xlabel("Time (ms)")
    plt.ylabel("Voltage (mV)")
    plt.title("Exponential Integrate-and-Fire Neuron Simulation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    example_simulation()
