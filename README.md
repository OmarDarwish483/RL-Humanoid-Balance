# 🤖 RL Humanoid Balance: Continuous Soft Actor-Critic for Robotic Control

**Train a humanoid robot to balance, track targets, and recover from collisions using state-of-the-art Deep Reinforcement Learning in a 3D physics gym.**

This Jupyter Notebook implements **Soft Actor-Critic (SAC)**, a maximum entropy reinforcement learning algorithm, to solve continuous control tasks for a simulated humanoid robot. The notebook combines **mathematical foundations**, **PyTorch neural network implementations**, and an **interactive 3D physics simulator** (Three.js + Cannon.js) to visualize the robot's balancing behavior under dynamic conditions like wind turbulence and projectile impacts.

---

## 📖 Overview

### **Problem Statement**
Humanoid robots must coordinate **multi-joint skeletons** in continuous action spaces (e.g., applying motor torques to hinges) to perform tasks like walking, jumping, or recovering from disturbances. Traditional RL algorithms struggle with:
- **Continuous action spaces** (e.g., torque ranges for each joint).
- **Overestimation bias** in Q-value estimates.
- **Exploration-exploitation trade-offs** in high-dimensional state spaces.

### **Solution: Soft Actor-Critic (SAC)**
SAC addresses these challenges by:
1. **Entropy Regularization**: Encourages exploration by maximizing both reward and policy entropy.
2. **Gaussian Policies**: Outputs mean and log-standard deviation for continuous actions, enabling smooth control.
3. **Twin Q-Critics**: Uses two Q-networks to mitigate overestimation bias.
4. **Reparameterization Trick**: Enables gradient-based optimization through stochastic action sampling.

### **Key Features**
- **Interactive 3D Gym**: Drag a target orb, toggle wind, or throw projectiles to test the robot's balance.
- **Torque Visualization**: Joints change color (green → red) to indicate stress levels.
- **Physics Engine**: Cannon.js simulates rigid-body dynamics at 60 FPS.
- **PyTorch Implementation**: Modular actor-critic networks with GPU support.

---

## 🗂️ Notebook Structure

| #  | Section                          | Description                                                                                     |
|----|----------------------------------|-------------------------------------------------------------------------------------------------|
| 1  | **Setup & Configuration**        | Installs dependencies (PyTorch, Matplotlib, etc.) and configures a dark-themed plotting style.  |
| 2  | **Theory of Maximum Entropy RL** | Covers SAC mathematics: entropy regularization, Gaussian policies, and twin Q-critics.         |
| 3  | **Gaussian Actor Network**       | Implements the PyTorch actor network outputting continuous action distributions.                |
| 4  | **Twin Q-Critic Networks**       | Builds dual critic networks to avoid Q-value overestimation.                                   |
| 5  | **SAC Update Algorithms**        | Defines actor/critic loss functions and optimization steps.                                    |
| 6  | **Policy Verification**          | Tests forward passes and reparameterization sampling.                                          |
| 7  | **Interactive 3D Gym**           | Embeds a WebGL physics simulator with PD controllers and real-time torque visualization.       |
| 8  | **Summary & LinkedIn Post Kit**  | Provides pre-written social media content and visual capturing tips.                           |

---

## 🔬 Key Techniques & Libraries

### **Core Libraries**
| Library          | Purpose                                                                                     |
|------------------|---------------------------------------------------------------------------------------------|
| `PyTorch`        | Neural network implementation (actor, critics) and GPU acceleration.                       |
| `Cannon.js`      | 3D rigid-body physics engine for simulating the humanoid.                                   |
| `Three.js`       | WebGL rendering for the interactive gym.                                                    |
| `Matplotlib`     | Visualization of training metrics (dark-themed plots).                                     |
| `IPywidgets`     | Interactive notebook controls (e.g., buttons for turbulence/projectiles).                  |

### **Key Methods**
| Technique                     | Description                                                                                 |
|-------------------------------|---------------------------------------------------------------------------------------------|
| **Soft Actor-Critic (SAC)**   | Maximum entropy RL algorithm for continuous control.                                        |
| **Gaussian Policy**           | Actor network outputs mean and log-standard deviation for action sampling.                  |
| **Reparameterization Trick**  | Enables gradient-based optimization through stochastic actions.                            |
| **Twin Q-Critics**            | Dual Q-networks to reduce overestimation bias.                                              |
| **Entropy Regularization**    | Balances exploration (entropy) and exploitation (reward).                                  |
| **PD Joint Controllers**      | Proportional-derivative controllers for smooth motor torque application.                    |

---

## 🚀 How to Run

### **Prerequisites**
- Python 3.8+
- Jupyter Notebook/Lab
- NVIDIA GPU (optional, for CUDA acceleration)

### **Step-by-Step Instructions**

1. **Clone the Repository** (if applicable):
   ```bash
   git clone https://github.com/your-repo/RL_Humanoid_Balance.git
   cd RL_Humanoid_Balance
   ```

2. **Install Dependencies**:
   ```bash
   pip install torch matplotlib seaborn scikit-learn ipywidgets jupyter
   ```

3. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook RL_Humanoid_Balance.ipynb
   ```

4. **Run All Cells**:
   - Execute cells sequentially (Shift+Enter).
   - The interactive 3D gym will render in the notebook output.

5. **Interact with the Gym**:
   - **Orbit Controls**: Left-click + drag to rotate, right-click to pan, scroll to zoom.
   - **Target Orb**: Drag the golden sphere to make the robot track it.
   - **Turbulence/Projectiles**: Click buttons to test the robot's recovery.

---

## 📊 Results & Insights

### **Key Observations**
1. **Balancing Behavior**:
   - The humanoid successfully tracks the target orb by adjusting joint torques in real-time.
   - Under wind turbulence or projectile impacts, the robot recovers within **~1-2 seconds**.

2. **Torque Visualization**:
   - Joints turn **red** when nearing maximum torque capacity, indicating stress.
   - The policy learns to distribute torque evenly to avoid overloading single joints.

3. **Exploration vs. Exploitation**:
   - The entropy term (`α`) encourages the robot to try diverse actions early in training.
   - As training progresses, the policy converges to smoother, more deterministic movements.

### **Sample Outputs**
| Visualization               | Description                                                                                 |
|-----------------------------|---------------------------------------------------------------------------------------------|
| ![Gym Screenshot](https://via.placeholder.com/400x250/0f172a/34d399?text=3D+Gym) | Interactive 3D gym with torque heatmap (green = low stress, red = high stress).            |
| ![Policy Sampling](https://via.placeholder.com/400x250/0f172a/f1f5f9?text=Policy+Output) | Gaussian policy outputs (mean and log-standard deviation) for a sample state.              |
| ![Loss Curves](https://via.placeholder.com/400x250/0f172a/10b981?text=Loss+Curves) | Training curves for actor/critic losses (dark-themed Matplotlib plot).                     |

---

## 💡 Possible Extensions

| Idea                          | Description                                                                                 |
|-------------------------------|---------------------------------------------------------------------------------------------|
| **Multi-Agent SAC**           | Train multiple humanoids to collaborate (e.g., carrying objects).                           |
| **Curriculum Learning**       | Gradually increase task difficulty (e.g., start with balancing, then add walking).          |
| **Sim-to-Real Transfer**      | Deploy the trained policy on a physical robot (e.g., using ROS).                            |
| **Hierarchical RL**           | Add a high-level planner to decompose tasks (e.g., "walk to target" → "balance").           |
| **Advanced Physics**          | Replace Cannon.js with PyBullet or MuJoCo for more realistic simulations.                   |
| **Hyperparameter Tuning**     | Optimize `α` (entropy coefficient) or network architectures with Bayesian optimization.      |
| **Explainability**            | Use SHAP values or attention mechanisms to interpret the policy's decisions.                |

---

## 📊 Contributors

### Omar Hany Darwish

- **GitHub**: [OmarHanyDarwish](https://github.com/OmarDarwish483)
- **LinkedIn**: [Omar Hany Darwish](https://www.linkedin.com/in/omardrwish/)
- **Email**: darwishomar158@gmail.com
```

---

**Badges** (Add to the top of your README):
```markdown
![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)