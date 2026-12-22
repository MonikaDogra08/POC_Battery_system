# POC_Battery_system

In Battery Industrial AI project, we implemented two important predictive maintenance indicators: State of Health (SOH) and Remaining Useful Life (RUL).
SOH tells us the current health of a battery compared with its original reference capacity.
RUL estimates how many additional discharge observations remain before the battery reaches its defined End-of-Life threshold.
For this POC, we have used 75% SOH as the project-defined EOL threshold. This is a modelling assumption rather than a universal battery safety standard.
For example, if the model predicts 96 remaining observations, it means approximately 96 discharge observations are estimated to remain before reaching that threshold. It does not automatically mean 96 calendar days or 96 complete battery cycles.
Together, SOH and RUL help us understand the battery's current condition and estimate its remaining useful life.
