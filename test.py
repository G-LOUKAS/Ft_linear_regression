import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.scatter([1, 2, 3], [2, 4, 5])
plt.plot([1, 3], [2, 5])
plt.xlabel("hours")
plt.savefig("test.png")