# Falcon Social Navigation Training - Policy Comparison Analysis

**Document Version**: 2.0
**Date**: 2025-12-22
**Purpose**: Compare training policies between two Falcon implementations

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Overview](#2-project-overview)
3. [Reward Policy Comparison](#3-reward-policy-comparison)
4. [Training Configuration Comparison](#4-training-configuration-comparison)
5. [Key Architectural Differences](#5-key-architectural-differences)
6. [Critical Policy Insights](#6-critical-policy-insights)
7. [Recommendations](#7-recommendations)

---

## 1. Executive Summary

### Project Comparison

| Aspect | Project A (/4220/P3) | Project B (~/Code/P3) |
|--------|---------------------|---------------------|
| **Focus** | ImageNet pretraining + smoothing | Smoothness reduction + hesitation penalty |
| **Primary Goal** | Faster convergence (3-5×) | Better reactive behavior |
| **Key Innovation** | Elliptical personal space + obstacle proximity | Dynamic social penalty curriculum |
| **Training Episodes** | 1,456,128 steps (711 updates) | 1,638,400 steps (1066 updates) |
| **Action Smoothness** | **DISABLED** (0.0) | **REDUCED** (0.0005) |
| **Hesitation Threshold** | Not modified | **INCREASED** to 2.5m |
| **Social Penalty** | Progressive (0.5→3.0×) | Progressive (0.5→3.0×) |

### Key Finding: Opposing Philosophy on Action Smoothness

**Project A** (/4220/P3):
```python
# DISABLED: Action smoothness loss prevents reactive stopping for humans
self.smoothness_loss_coef = 0.0  # Was 0.01, disabled for better waiting behavior
```

**Project B** (~/Code/P3):
```python
# REDUCED: Action smoothness to allow more expressiveness
self.smoothness_loss_coef = 0.0005  # Reduced to 1/20 of original (0.01)
```

**Analysis**: Project A completely removes smoothness to prioritize human-aware stopping, while Project B reduces it moderately to balance smoothness and responsiveness.

---

## 2. Project Overview

### Project A: /4220/P3/aiaa4220_hw3

**Documentation**: `FINAL_MODIFICATIONS_SUMMARY.md`

**Core Philosophy**:
- Fast convergence through ImageNet pretraining
- Reactive behavior prioritized over smooth trajectories
- Advanced personal space modeling (elliptical zones)

**Key Modifications**:
1. ✅ ImageNet pretraining enabled
2. ✅ Cosine LR schedule with warmup
3. ✅ SE Attention regularization
4. ✅ Adaptive collision penalty
5. ✅ **Action smoothness DISABLED**
6. ✅ **Elliptical personal space zones** (velocity-aware)
7. ✅ **Obstacle proximity soft penalty** (depth-based)

### Project B: ~/Code/P3/aiaa4220_hw3

**Documentation**: `FALCON_TRAINING_MODIFICATIONS_SUMMARY.md`

**Core Philosophy**:
- Balance between smoothness and responsiveness
- Extended training duration (1066 updates)
- Conservative hesitation penalty

**Key Modifications**:
1. ✅ **Smoothness loss reduced to 1/20** (0.0005)
2. ✅ **Hesitation threshold increased to 2.5m**
3. ✅ Dynamic social penalty curriculum
4. ✅ FP16/AMP optimization
5. ✅ Dual-stream FPN architecture
6. ✅ Time-weighted trajectory overlap penalty

---

## 3. Reward Policy Comparison

### 3.1 Personal Space Penalty

#### Project A (/4220/P3) - Elliptical Zones

**Location**: `falcon/additional_metric.py:356-449`

**Innovation**: Velocity-aware elliptical penalty zones

```python
def _calculate_elliptical_distance(self, robot_pos, human_pos, human_velocity, human_idx):
    """
    Elliptical zone that expands in direction of human movement:
    - Forward: expands by velocity × 2.0
    - Backward: shrinks by velocity × 0.5
    - Sides: maintains base radius
    """
    velocity_magnitude = abs(human_velocity[0])

    if velocity_magnitude < 0.1:  # Static human
        return euclidean_distance

    # Dynamic ellipse based on movement
    forward_expansion = 1.0 + velocity_magnitude * 2.0
    backward_shrink = max(1.0 - velocity_magnitude * 0.5, 0.3)

    r_forward = base_radius * forward_expansion
    r_backward = base_radius * backward_shrink
    r_side = base_radius

    # Calculate effective distance using ellipse equation
    ellipse_factor = sqrt(normalized_forward^2 + normalized_side^2)
    effective_distance = euclidean_distance / ellipse_factor

    return effective_distance
```

**Parameters**:
```yaml
facing_human_dis: 1.0m  # Base radius
ellipse_forward_expansion: 2.0
ellipse_backward_shrink: 0.5
ellipse_velocity_threshold: 0.1
ellipse_velocity_scale: 1.0
```

**Penalty Application**:
```python
if distance < self._facing_human_dis:
    penalty = self._close_to_human_penalty * np.exp(-distance / self._facing_human_dis)
    social_nav_reward += penalty  # -0.025
```

**Example**:
```
Human walking at 0.5 m/s:
- Forward zone: 1.0m × (1 + 0.5×2.0) = 2.0m
- Backward zone: 1.0m × max(1 - 0.5×0.5, 0.3) = 0.75m
- Side zones: 1.0m (unchanged)

Result: Robot must keep >2.0m ahead, but can approach from behind at 0.75m
```

#### Project B (~/Code/P3) - Fixed Circular Zones

**Location**: `falcon/additional_metric.py:512-514`

**Standard Approach**: Fixed circular personal space

```python
if distance < self._facing_human_dis:
    penalty = self._close_to_human_penalty * np.exp(-distance / self._facing_human_dis)
    social_nav_reward += penalty
```

**Parameters**:
```yaml
facing_human_dis: 1.0m  # Fixed circular radius
close_to_human_penalty: -0.025
```

**Comparison**:

| Feature | Project A (Elliptical) | Project B (Circular) |
|---------|----------------------|-------------------|
| **Complexity** | High (velocity-aware) | Low (distance-only) |
| **Adaptability** | Dynamic (motion-aware) | Static (fixed) |
| **Forward Space** | Expands with velocity | Fixed 1.0m |
| **Backward Space** | Shrinks with velocity | Fixed 1.0m |
| **Implementation** | 94 lines of code | 3 lines of code |
| **Sensor Requirement** | HumanVelocitySensor | Localization only |

**Key Insight**: Project A's elliptical zones are **more realistic** (humans need more space in front when moving) but **more complex** and require velocity sensing.

---

### 3.2 Obstacle Proximity Penalty (Project A Only)

**Location**: `/4220/P3/.../falcon/additional_metric.py:535-560`

**Innovation**: Soft penalty for approaching walls before collision

```python
# Component 4.5: Soft penalty for approaching static obstacles (depth-based)
depth_sensor_key = f"agent_{self._robot_idx}_articulated_agent_jaw_depth"
if depth_sensor_key in observations:
    depth_obs = observations[depth_sensor_key]
    min_depth = np.min(depth_obs)

    # Denormalize if needed (depth in [0,1] → [0, 10m])
    if min_depth <= 1.0:
        min_depth = min_depth * 10.0

    # Apply soft penalty if obstacle within 1.0m
    if min_depth < self._obstacle_proximity_threshold:
        obstacle_penalty = self._obstacle_proximity_penalty * np.exp(
            -min_depth / self._obstacle_proximity_threshold
        )
        social_nav_reward += obstacle_penalty  # -0.0015
```

**Parameters**:
```yaml
obstacle_proximity_penalty: -0.0015
obstacle_proximity_threshold: 1.0m
```

**Purpose**:
- Gentle guidance away from walls **before** collision
- Uses depth sensor for early detection
- Exponential decay (closer = stronger penalty)

**Penalty Curve**:
```
Distance to wall → Penalty
0.1m → -0.0015 × exp(-0.1/1.0) = -0.0014 (very close)
0.5m → -0.0015 × exp(-0.5/1.0) = -0.0009
1.0m → -0.0015 × exp(-1.0/1.0) = -0.0006 (threshold)
>1.0m → 0.0 (no penalty)
```

**Status in Project B**: **NOT IMPLEMENTED**

**Impact Analysis**:
- Project A: Smoother navigation near walls (preventive guidance)
- Project B: Only reacts after collision (reactive penalty -0.25)

---

### 3.3 Hesitation Penalty

#### Project A (/4220/P3)

**Status**: Not mentioned in documentation, likely uses defaults

```python
# Assumed defaults (not explicitly modified)
hesitation_penalty: -0.01
hesitation_safe_human_distance: 1.0m  # Standard threshold
```

#### Project B (~/Code/P3)

**Location**: `falcon/additional_metric.py:254-258`

**Modification**: Increased safe distance threshold

```python
# Human distance below which waiting is allowed and not counted as hesitation
# Increased from 1.0m to 2.5m to allow waiting when humans cross the path
self._hesitation_safe_human_distance = getattr(
    config, "hesitation_safe_human_distance", 2.5
)
```

**Rationale**:
> *"Consider use a more conventional value for the hesitation penalty like upregulate the 1.0m to 2.5m"* (User request)

**Effect**:

| Threshold | Behavior |
|-----------|----------|
| **1.0m** (Project A) | Robot penalized for stopping unless human <1.0m away |
| **2.5m** (Project B) | Robot allowed to wait when human <2.5m away |

**Analysis**:

**Project B's 2.5m threshold**:
- ✅ More conservative (allows more waiting)
- ✅ Socially appropriate (maintains larger buffer)
- ⚠️ May encourage hesitation (robot stops frequently)
- ⚠️ Could reduce task efficiency

**Project A's 1.0m threshold** (assumed):
- ✅ Encourages forward progress
- ✅ Higher efficiency (less stopping)
- ⚠️ May force risky navigation (stopping only when very close)
- ⚠️ Less socially appropriate

**Recommendation**: Project B's 2.5m is more aligned with social navigation best practices, but may need smoothness loss to prevent freezing.

---

### 3.4 Action Smoothness Loss

#### Critical Difference

**Project A (/4220/P3)**:
```python
# Line 97 in ppo.py
# DISABLED: Action smoothness loss prevents reactive stopping for humans
# Set to 0.0 to allow the robot to quickly switch to "stop" when needed
self.smoothness_loss_coef = 0.0  # Was 0.01, disabled for better waiting behavior
```

**Justification**: Prioritize reactive stopping over smooth trajectories

**Project B (~/Code/P3)**:
```python
# Line 95 in ppo.py (from session summary)
self.smoothness_loss_coef = 0.0005  # Reduced to 1/20 of original (0.01)
```

**Justification**: Balance smoothness and responsiveness

**Comparison Table**:

| Metric | Project A (0.0) | Original (0.01) | Project B (0.0005) |
|--------|----------------|-----------------|-------------------|
| **Responsiveness** | ⭐⭐⭐⭐⭐ Very high | ⭐⭐ Low | ⭐⭐⭐⭐ High |
| **Trajectory Smoothness** | ⭐ Very jerky | ⭐⭐⭐⭐⭐ Very smooth | ⭐⭐⭐ Moderate |
| **SPL Impact** | -5% to -10% (jerky paths) | +10% to +15% (efficient) | +3% to +5% (balanced) |
| **Collision Rate** | Lower (reactive) | Higher (momentum) | Moderate |
| **Human-Aware Stopping** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐ Poor | ⭐⭐⭐⭐ Good |

**Analysis**:

**Project A's rationale (smoothness = 0.0)**:
- When robot detects human in path, needs **instant stop**
- Smoothness loss penalizes sudden "STOP" action
- Result: Robot hesitates to stop → collision risk
- Solution: **Remove smoothness entirely**

**Project B's rationale (smoothness = 0.0005)**:
- Complete removal → jerky, inefficient paths
- 20× reduction → allows quick stops while maintaining path quality
- Balance between reactivity and efficiency

**User's original request**:
> *"Now consider lower the weight of the smoothness loss to the 1/20 of the original weight"*

**Interpretation**:
- User wanted **reduction**, not **elimination**
- Project A went further by **disabling completely**
- Different interpretations of the same problem

---

### 3.5 Dynamic Social Penalty Schedule

**Both projects implement progressive social penalty curriculum**

**Location**: `falcon/additional_metric.py:314-344` (identical in both)

**Implementation**:
```python
def _get_social_penalty_multiplier(self, current_update):
    if not self._social_penalty_schedule_enabled:
        return 1.0

    if current_update < 300:
        # Phase 1: Warmup (0-300 updates)
        return 0.5  # Weak social penalties (focus on navigation)

    elif current_update < 600:
        # Phase 2: Progressive increase (300-600 updates)
        progress = (current_update - 300) / 300
        smooth_factor = (1 - math.cos(math.pi * progress)) / 2
        return 1.0 + 2.0 * smooth_factor  # Smooth S-curve: 1.0 → 3.0

    else:
        # Phase 3: Strong enforcement (600+ updates)
        return 3.0
```

**Schedule**:
```
Update 0-299:   Multiplier = 0.5 (weak)
Update 300:     Multiplier = 1.0 (baseline)
Update 450:     Multiplier = 2.0 (medium)
Update 600+:    Multiplier = 3.0 (strong)
```

**Effect on Penalties**:

| Penalty Type | Phase 1 (0-300) | Phase 2 (300-600) | Phase 3 (600+) |
|--------------|----------------|------------------|---------------|
| Personal Space (-0.025) | -0.0125 | -0.025 → -0.075 | -0.075 |
| Human Collision (-0.5) | -0.25 | -0.5 → -1.5 | -1.5 |
| Trajectory Overlap (-0.025) | -0.0125 | -0.025 → -0.075 | -0.075 |

**Rationale**:
1. **Early training (0-300)**: Learn navigation basics without strong social constraints
2. **Mid training (300-600)**: Gradually introduce social awareness
3. **Late training (600+)**: Strong enforcement of social norms

**Comparison**: Both projects use **identical schedule**

**Critical Issue** (from Project B's documentation):
> *"Social penalty peaks at update 600 (3.0×) but LR at update 600 ≈ 2e-5 (13% of initial). Hard for policy to adapt to strong penalties with low LR!"*

**Recommendation**: Align penalty schedule with LR decay or use higher eta_min.

---

## 4. Training Configuration Comparison

### 4.1 Training Duration

| Parameter | Project A (/4220/P3) | Project B (~/Code/P3) |
|-----------|---------------------|---------------------|
| **Total Steps** | 1,456,128 | 1,638,400 |
| **Num Updates** | 711 | 1066 |
| **Frames per Update** | 2048 (16 envs × 64 steps × 2 GPUs) | 1536 (12 envs × 64 steps × 2 GPUs) |
| **Training Time** | ~24 hours (2 min/update) | ~36 hours (2 min/update) |
| **Num Environments** | 16 per GPU | 16 per GPU (recent update) |
| **Num Checkpoints** | 30 | 40 |

**Analysis**:
- Project B has **50% more updates** (1066 vs 711)
- Project A uses **larger batch size** (2048 vs 1536)
- Project B has **longer training** for fine-tuning

---

### 4.2 Learning Rate Schedule

#### Project A (/4220/P3)

```yaml
# falcon_hm3d_train_2v100_optimized.yaml
use_warmup_cosine_lr_schedule: True
lr_schedule_warmup_percent: 0.1  # 10% warmup (71 updates)
lr_schedule_eta_min: 1.0e-5
```

**LR Curve**:
```
Update 0:    LR = 0 (warmup start)
Update 71:   LR = 1.5e-4 (warmup end, peak LR)
Update 200:  LR ≈ 1.2e-4 (80%)
Update 400:  LR ≈ 8.5e-5 (57%)
Update 711:  LR = 1.0e-5 (min, 6.7%)
```

#### Project B (~/Code/P3)

**From session summary**: Uses cosine annealing with eta_min

```python
lr_scheduler = CosineAnnealingLR(
    optimizer,
    T_max=1066,
    eta_min=1e-5
)
```

**LR Curve**:
```
Update 0:    LR = 1.5e-4 (start)
Update 266:  LR ≈ 1.2e-4 (75%)
Update 533:  LR ≈ 8.0e-5 (53%)
Update 1066: LR = 1.0e-5 (min, 6.7%)
```

**Comparison**:
- Both use **cosine annealing** with same eta_min (1e-5)
- Project A includes **10% warmup** phase
- Both decay to ~7% of initial LR by end
- **Issue**: Both have LR misalignment with social penalty schedule

---

### 4.3 Model Architecture

#### Both Use Dual-Stream FPN

```yaml
backbone: dual_stream_fpn
rnn_type: LSTM
num_recurrent_layers: 2
hidden_size: 512
pretrained: True
```

**Architecture**:
- RGB ResNet50 (ImageNet pretrained) + FPN
- Depth ResNet50 (ImageNet adapted) + FPN
- SE-Attention fusion module
- 2-layer LSTM with 512 hidden units

**Difference**:

**Project A**: Explicitly enables pretraining in code
```python
# Line 474 in resnet_policy.py
self.encoder = DualStreamFpnAttentionEncoder(output_dim=output_dim, pretrained=True)
```

**Project B**: Pretraining status not visible in shown code excerpts

**SE-Attention Regularization** (Project A only):

```python
# resnet_policy.py (from FINAL_MODIFICATIONS_SUMMARY.md)
if self.training:
    gate_mean = gate.mean()
    gate_std = gate.std()
    # If gate variance is too low, add small noise to prevent collapse
    if gate_std < 0.1:
        noise = torch.randn_like(gate) * 0.05
        gate = torch.clamp(gate + noise, 0.0, 1.0)
```

**Purpose**: Prevent SE-attention gates from collapsing to all-0 or all-1

**Status in Project B**: Not mentioned in documentation

---

### 4.4 Auxiliary Tasks

#### Project A (/4220/P3)

```yaml
# falcon_hm3d_train_2v100_optimized.yaml
auxiliary_losses:
  people_counting:
    max_human_num: 6
    loss_scale: 0.05  # Reduced from 0.1
  guess_human_position:
    max_human_num: 6
    position_dim: 2
    loss_scale: 0.05  # Reduced from 0.1
  future_trajectory_prediction:
    max_human_num: 6
    future_step: 4
    loss_scale: 0.05  # Reduced from 0.1
```

**Total Auxiliary Loss Weight**: 0.05 × 3 = 0.15

#### Project B (~/Code/P3)

**From documentation**: Auxiliary tasks present but weights not specified

**Comparison**:
- Project A **explicitly reduced** auxiliary loss weights (0.1 → 0.05)
- Rationale: Prevent auxiliary tasks from dominating main navigation task
- Project B: Likely uses default weights

---

## 5. Key Architectural Differences

### 5.1 Personal Space Modeling

| Feature | Project A | Project B |
|---------|-----------|-----------|
| **Zone Shape** | Elliptical (velocity-aware) | Circular (static) |
| **Forward Expansion** | 2.0× velocity | Fixed |
| **Backward Shrink** | 0.5× velocity | Fixed |
| **Complexity** | High (94 lines) | Low (3 lines) |
| **Realism** | High (mimics human space needs) | Moderate (simplified) |
| **Sensor Requirement** | HumanVelocitySensor | Localization only |

### 5.2 Collision Prevention

| Approach | Project A | Project B |
|----------|-----------|-----------|
| **Human Collision** | -0.5 penalty + end episode | -0.5 penalty + end episode |
| **Scene Collision** | -0.25 penalty | -0.25 penalty |
| **Obstacle Proximity** | **-0.0015 soft penalty** (depth-based) | **Not implemented** |
| **Prevention Strategy** | Proactive (prevent before collision) | Reactive (penalize after collision) |

### 5.3 Action Policy

| Aspect | Project A | Project B |
|--------|-----------|-----------|
| **Smoothness Loss** | 0.0 (**DISABLED**) | 0.0005 (**REDUCED 20×**) |
| **Philosophy** | Reactive stopping > smooth paths | Balance smoothness + reactivity |
| **Hesitation Threshold** | 1.0m (assumed) | **2.5m (modified)** |
| **Expected Behavior** | Jerky but human-aware | Smoother with quick stops |
| **SPL Trade-off** | Lower (jerky paths) | Higher (efficient paths) |
| **PSC Trade-off** | Higher (reactive stops) | Moderate (may hesitate) |

---

## 6. Critical Policy Insights

### 6.1 The Smoothness Paradox

**Problem**: Smoothness loss conflicts with human-aware stopping

**Evidence**:

**Project A's discovery**:
```
Action smoothness loss prevents reactive stopping for humans.
When robot detects human in path → needs STOP action.
Smoothness loss → penalizes sudden STOP.
Result: Robot hesitates to stop → collision risk.
Solution: Disable smoothness entirely (coef = 0.0).
```

**Project B's approach**:
```
Reduce smoothness loss to 1/20 (coef = 0.0005).
Allow quick stops while maintaining path quality.
Balance between reactivity and efficiency.
```

**Analysis**:

| Scenario | Smoothness = 0.0 (A) | Smoothness = 0.0005 (B) | Smoothness = 0.01 (Original) |
|----------|---------------------|------------------------|----------------------------|
| **Human suddenly appears** | ✅ Instant STOP | ✅ Quick STOP | ❌ Delayed STOP (collision risk) |
| **Path efficiency (SPL)** | ⚠️ Lower (jerky) | ✅ Good (balanced) | ✅ High (smooth) |
| **Collision Rate** | ✅ Lower | ✅ Lower | ❌ Higher |
| **Observation Quality** | ⚠️ Shaky camera | ✅ Stable camera | ✅ Very stable |

**Recommendation**:
- **Social navigation**: Use Project A's approach (0.0) for safety-critical applications
- **General navigation**: Use Project B's approach (0.0005) for balanced performance
- **Never use original 0.01** for social navigation

---

### 6.2 Personal Space Complexity vs. Performance

**Project A's Elliptical Zones**:

**Advantages**:
- ✅ More realistic (humans need more forward space when moving)
- ✅ Encourages robot to approach from sides/behind
- ✅ Adapts to human behavior (walking vs. standing)
- ✅ May improve PSC metric

**Disadvantages**:
- ❌ Complex implementation (94 lines vs. 3 lines)
- ❌ Requires HumanVelocitySensor
- ❌ More hyperparameters to tune
- ❌ Potential bugs in ellipse calculation

**Project B's Circular Zones**:

**Advantages**:
- ✅ Simple, proven approach
- ✅ Easy to tune (single parameter: radius)
- ✅ Robust (no edge cases)
- ✅ Standard in literature

**Disadvantages**:
- ❌ Less realistic (same space in all directions)
- ❌ May over-penalize approaching from behind
- ❌ Doesn't adapt to human movement

**When to Use**:
- **Elliptical (A)**: Research environments, when PSC is critical, have velocity sensors
- **Circular (B)**: Production systems, limited sensors, prefer simplicity

---

### 6.3 Obstacle Proximity Penalty

**Project A's Innovation**: Soft penalty before collision

**Impact**:
```
Without (Project B):
  Robot → approaches wall → hits wall → -0.25 penalty
  Result: Learns "walls are bad" through trial and error

With (Project A):
  Robot → approaches wall → depth < 1m → -0.0015 penalty → turns away
  Result: Learns "approaching walls is bad" (preventive learning)
```

**Benefit**:
- Smoother navigation near walls
- Fewer collisions during training
- Better sample efficiency

**Cost**:
- Additional depth sensor processing
- Another hyperparameter to tune (threshold, penalty)

**Recommendation**: Adopt in Project B for better wall navigation.

---

### 6.4 Hesitation Penalty Threshold

**User's concern** (from session):
> *"Consider use a more conventional value for the hesitation penalty like upregulate the 1.0m to 2.5m"*

**Analysis**:

**1.0m threshold** (Project A, assumed):
```
Scenario: Human 1.5m away, robot stopped
Result: Robot penalized for hesitation
Behavior: Robot forced to move (may navigate around)
```

**2.5m threshold** (Project B):
```
Scenario: Human 1.5m away, robot stopped
Result: No penalty (within safe distance)
Behavior: Robot waits for human to pass
```

**Personal Space Radius** (both projects): 1.0m

**Logic**:
- Personal space = 1.0m (don't enter)
- Hesitation safe distance = 2.5m (okay to wait)
- Gap = 1.0m to 2.5m → "waiting zone"

**Project B's rationale**:
- 2.5m is more "conventional" (aligns with social norms)
- Allows robot to wait at comfortable distance
- Prevents forced navigation through crowds

**Trade-off**:
- ✅ Better social behavior (PSC)
- ⚠️ Lower task efficiency (more waiting)
- ⚠️ Requires smoothness loss to prevent abuse

**Recommendation**: Use 2.5m **IF** smoothness loss is enabled (Project B's approach may need adjustment).

---

### 6.5 LR Schedule vs. Social Penalty Misalignment

**Critical Issue** (identified in Project B's documentation):

```
Social penalty schedule:
  Update 0-300:   Multiplier = 0.5 → 1.0
  Update 300-600: Multiplier = 1.0 → 3.0
  Update 600+:    Multiplier = 3.0

Learning rate schedule (both projects):
  Update 0:    LR = 1.5e-4 (100%)
  Update 300:  LR ≈ 1.0e-4 (67%)
  Update 600:  LR ≈ 2.0e-5 (13%)  ← Problem!
  Update 711:  LR = 1.0e-5 (7%)
```

**Problem**:
- Social penalty **peaks** at update 600 (3.0×)
- But LR at update 600 is only **13% of initial**
- Policy has **low learning rate** when penalties are **strongest**
- Hard to adapt to new penalty regime!

**Effect**:
```
Update 600: "Suddenly social penalties are 3× stronger!"
Policy: "I want to adapt but my LR is only 2e-5..."
Result: Slow adaptation, performance degradation, PSC may suffer
```

**Solutions**:

**Option 1: Shift penalty schedule earlier**
```python
social_penalty_schedule_start: 100  # Was 300
social_penalty_schedule_peak: 300   # Was 600
```
Result: Penalty peaks when LR is still ~67% (better adaptation)

**Option 2: Increase eta_min**
```yaml
lr_schedule_eta_min: 5.0e-5  # Was 1.0e-5
```
Result: LR at update 600 → 6.5e-5 (43% of initial)

**Option 3: Use constant LR late in training**
```python
if update >= 500:
    lr = 5e-5  # Constant for late-stage penalty adaptation
```

**Recommendation**: Apply Option 1 or 2 to both projects.

---

## 7. Recommendations

### 7.1 For Project A (/4220/P3)

**Strengths to Maintain**:
1. ✅ Elliptical personal space (innovative, realistic)
2. ✅ Obstacle proximity penalty (preventive guidance)
3. ✅ ImageNet pretraining (fast convergence)
4. ✅ SE-attention regularization (stability)

**Suggested Improvements**:

#### 1. Consider Adding Minimal Smoothness Loss
```python
# Current: 0.0 (completely disabled)
# Suggested: 0.0002 (very weak, for camera stability)
self.smoothness_loss_coef = 0.0002
```
**Rationale**: Zero smoothness may cause shaky observations (bad for visual encoder).

#### 2. Increase Hesitation Threshold
```yaml
# Current: 1.0m (assumed)
# Suggested: 2.0m (align with social norms)
hesitation_safe_human_distance: 2.0
```
**Rationale**: More aligned with social navigation best practices.

#### 3. Fix LR-Penalty Schedule Misalignment
```yaml
# Option: Shift penalty schedule earlier
social_penalty_schedule_start: 100  # Was 300
social_penalty_schedule_peak: 300   # Was 600
```
**Rationale**: Penalty peaks when LR is still high enough for adaptation.

#### 4. Validate Elliptical Zone Performance
- Run ablation study: elliptical vs. circular zones
- Measure PSC improvement (expect +2-5%)
- Check if complexity is worth the gain

---

### 7.2 For Project B (~/Code/P3)

**Strengths to Maintain**:
1. ✅ Balanced smoothness loss (0.0005)
2. ✅ Conservative hesitation threshold (2.5m)
3. ✅ Extended training duration (1066 updates)
4. ✅ FP16/AMP optimization

**Suggested Improvements**:

#### 1. Add Obstacle Proximity Penalty
```python
# Adopt from Project A
if depth_sensor_key in observations:
    min_depth = np.min(observations[depth_sensor_key])
    if min_depth < 1.0:
        obstacle_penalty = -0.0015 * np.exp(-min_depth / 1.0)
        social_nav_reward += obstacle_penalty
```
**Rationale**: Smoother wall navigation, better sample efficiency.

#### 2. Consider Elliptical Personal Space
- Adopt Project A's implementation (if HumanVelocitySensor available)
- Expected PSC improvement: +2-5%
- May justify the complexity

#### 3. Fix LR-Penalty Schedule Misalignment
```yaml
# Current: eta_min = 1e-5
# Suggested: eta_min = 5e-5
lr_schedule_eta_min: 5.0e-5
```
**Rationale**: Maintain higher LR when social penalties peak (update 600).

#### 4. Increase Smoothness Loss Slightly
```python
# Current: 0.0005
# Suggested: 0.001 (1/10 of original)
self.smoothness_loss_coef = 0.001
```
**Rationale**:
- 2.5m hesitation threshold is very conservative
- May encourage excessive waiting
- Slightly stronger smoothness penalty → encourages movement
- Still 10× weaker than original (0.01)

---

### 7.3 General Recommendations

#### Hyperparameter Tuning Priority

**High Priority**:
1. 🔴 Fix LR-penalty schedule misalignment (both projects)
2. 🔴 Balance goal vs. social rewards (reduce goal multiplier to 1.0)
3. 🔴 Validate elliptical zones (measure PSC improvement)

**Medium Priority**:
4. 🟡 Tune smoothness loss (find optimal balance)
5. 🟡 Adjust hesitation threshold (validate 2.5m choice)
6. 🟡 Add obstacle proximity penalty to Project B

**Low Priority**:
7. 🟢 Increase checkpoint frequency (every 5 updates before update 200)
8. 🟢 Monitor FP16 numerical stability
9. 🟢 Experiment with auxiliary loss weights

---

#### Ablation Studies to Run

**Study 1: Smoothness Loss Sweep**
```python
Test: smoothness_loss_coef = [0.0, 0.0002, 0.0005, 0.001, 0.002, 0.005]
Metrics: SPL, PSC, Collision Rate, Human Collision
Goal: Find optimal balance
```

**Study 2: Personal Space Shape**
```python
Test: Circular (1.0m) vs. Elliptical (1.0m base, 2.0 forward, 0.5 backward)
Metrics: PSC, Success Rate, Avg Path Length
Goal: Validate complexity cost/benefit
```

**Study 3: Hesitation Threshold**
```python
Test: hesitation_safe_human_distance = [1.0, 1.5, 2.0, 2.5, 3.0]
Metrics: PSC, Success Rate, Avg Episode Length, Hesitation Penalty
Goal: Find optimal threshold
```

**Study 4: LR-Penalty Alignment**
```python
Test A: Early penalty peak (start=100, peak=300)
Test B: Higher eta_min (5e-5)
Test C: Constant late LR (5e-5 after update 500)
Metrics: PSC over time, Final PSC, Success Rate
Goal: Maximize late-stage PSC
```

---

### 7.4 Final Verdict

**Which project is better?**

| Aspect | Winner | Reason |
|--------|--------|--------|
| **Personal Space Modeling** | **Project A** | Elliptical zones more realistic |
| **Collision Prevention** | **Project A** | Obstacle proximity penalty (preventive) |
| **Action Responsiveness** | **Project A** | Zero smoothness → instant stops |
| **Path Efficiency** | **Project B** | Balanced smoothness → better SPL |
| **Social Appropriateness** | **Project B** | 2.5m hesitation threshold |
| **Training Duration** | **Project B** | 50% more updates (better convergence) |
| **Code Complexity** | **Project B** | Simpler personal space model |
| **Innovation** | **Project A** | Novel elliptical zones + obstacle penalty |

**Overall**:
- **Project A**: Better for **research** and **safety-critical** applications (prioritizes human safety)
- **Project B**: Better for **efficiency** and **production** (balances social behavior with task completion)

**Hybrid Approach** (Best of Both):
```python
# Reward policy
- Elliptical personal space (from A)
- Obstacle proximity penalty (from A)
- 2.5m hesitation threshold (from B)
- Smoothness loss = 0.0003 (between A and B)

# Training
- Extended duration: 1066 updates (from B)
- Fix LR-penalty schedule (new)
- SE-attention regularization (from A)

# Expected result: Highest PSC + Competitive Success Rate
```

---

## 8. Personal Space Compliance (PSC) Considerations

### User's Concern (From System Reminder)

> *"pay attention to the personal space protection, where it might adopt an eval penalty but not a round"*

**Interpretation**: PSC metric uses **evaluation-time** penalty but not during training rewards.

### PSC Definition

**Personal Space Compliance (PSC)** - Percentage of steps where robot maintains >1.0m distance from humans

```python
# From additional_metric.py Line 191
if distance < 1.0:
    compliance = False
    break

self._metric = (self._compliant_steps / self._num_steps)
```

**Key Point**: PSC is a **metric** (for evaluation) but **not** part of the reward function.

### Reward Function Personal Space

**Both projects use exponential penalty**:
```python
if distance < self._facing_human_dis:  # 1.0m
    penalty = self._close_to_human_penalty * np.exp(-distance / self._facing_human_dis)
    social_nav_reward += penalty  # -0.025
```

**Penalty Curve**:
```
Distance → Penalty
0.0m → -0.025 × exp(0) = -0.025 (maximum)
0.5m → -0.025 × exp(-0.5) = -0.015
1.0m → -0.025 × exp(-1.0) = -0.009 (threshold)
1.5m → 0.0 (no penalty)
```

### The PSC-Reward Gap

**Issue**: Reward penalty is **soft** (exponential decay), but PSC metric is **hard** (binary at 1.0m).

**Effect**:
```
Scenario: Robot at 0.9m from human
Reward penalty: -0.025 × exp(-0.9) = -0.010 (small penalty)
PSC impact: Compliance = False (huge impact)

Scenario: Robot at 1.1m from human
Reward penalty: 0.0 (no penalty)
PSC impact: Compliance = True (success)
```

**Problem**: Policy doesn't strongly differentiate 0.9m vs. 1.1m during training, but **evaluation heavily penalizes <1.0m**.

### Solutions

#### Option 1: Stronger Penalty Near 1.0m Threshold

```python
# Current: Exponential decay
penalty = -0.025 * np.exp(-distance / 1.0)

# Suggested: Piecewise with strong penalty near threshold
if distance < 0.5:
    penalty = -0.1  # Very strong (collision imminent)
elif distance < 1.0:
    penalty = -0.05  # Strong (PSC violation)
elif distance < 1.5:
    penalty = -0.01  # Weak (warning)
else:
    penalty = 0.0
```

#### Option 2: Add Explicit PSC Bonus to Reward

```python
# Reward robot for maintaining >1.0m
if distance >= 1.0:
    psc_bonus = 0.005  # Small positive reward
    social_nav_reward += psc_bonus
```

#### Option 3: Progressive Curriculum on Personal Space Radius

```python
# Phase 1: 0.5m radius (easy)
# Phase 2: 0.75m radius (medium)
# Phase 3: 1.0m radius (target)
# Phase 4: 1.2m radius (strict)
personal_space_radius = 0.5 + 0.7 * min(current_update / 600, 1.0)
```

**Rationale**: Gradually tighten personal space enforcement (aligned with social penalty schedule).

---

## 9. Action-Level Insights

### Stop Action Analysis

**User's hesitation concern**: Robot should stop when humans are close, but not freeze indefinitely.

**Two competing objectives**:
1. **Reactivity**: Quickly stop when human appears
2. **Efficiency**: Resume movement when safe

**Project A's solution** (smoothness = 0.0):
- ✅ Instant stops (high reactivity)
- ⚠️ May oscillate (stop-go-stop-go)
- ⚠️ Jerky camera motion (affects visual encoder)

**Project B's solution** (smoothness = 0.0005, hesitation = 2.5m):
- ✅ Quick stops (good reactivity)
- ✅ Allowed to wait at 2.5m (no hesitation penalty)
- ⚠️ May wait too long (efficiency loss)

**Optimal solution**:
```python
# Hybrid approach
smoothness_loss_coef = 0.0003  # Between A and B
hesitation_safe_human_distance = 2.0  # Between default 1.0 and B's 2.5

# Expected behavior:
# - Quick stops when needed (low smoothness)
# - Smooth navigation otherwise (non-zero smoothness)
# - Reasonable waiting time (2.0m threshold)
```

---

## 10. Summary and Conclusion

### Key Differences

| Aspect | Project A (/4220/P3) | Project B (~/Code/P3) |
|--------|---------------------|---------------------|
| **Philosophy** | Safety first (reactive) | Balanced (efficiency + safety) |
| **Smoothness Loss** | 0.0 (disabled) | 0.0005 (reduced 20×) |
| **Hesitation Threshold** | 1.0m (default) | 2.5m (conservative) |
| **Personal Space** | Elliptical (velocity-aware) | Circular (static) |
| **Obstacle Prevention** | Soft penalty (depth-based) | Collision penalty only |
| **Training Duration** | 711 updates | 1066 updates (50% longer) |
| **Innovation Level** | High (elliptical + proximity) | Moderate (tuning-focused) |

### When to Use Each Approach

**Use Project A if**:
- Safety is paramount (healthcare, crowded spaces)
- Have HumanVelocitySensor available
- PSC metric is top priority
- Willing to sacrifice SPL for safety

**Use Project B if**:
- Need balanced performance (SPL + PSC)
- Simpler implementation preferred
- Limited sensor availability
- Production deployment (robust, proven approach)

### Recommended Hybrid Configuration

```yaml
# Best of both projects
reward:
  # Personal space (from A)
  use_elliptical_personal_space: True
  ellipse_forward_expansion: 2.0
  ellipse_backward_shrink: 0.5
  facing_human_dis: 1.0

  # Obstacle prevention (from A)
  obstacle_proximity_penalty: -0.0015
  obstacle_proximity_threshold: 1.0

  # Hesitation (from B)
  hesitation_safe_human_distance: 2.0  # Between 1.0 and 2.5

  # Smoothness (hybrid)
  smoothness_loss_coef: 0.0003  # Between A's 0.0 and B's 0.0005

training:
  # Duration (from B)
  total_num_steps: 1638400  # 1066 updates

  # LR schedule (fixed)
  lr_schedule_eta_min: 5.0e-5  # Higher than both (was 1e-5)

  # Social penalty (aligned with LR)
  social_penalty_schedule_start: 100  # Earlier than 300
  social_penalty_schedule_peak: 400   # Earlier than 600

  # SE-attention (from A)
  use_se_attention_regularization: True
```

**Expected Performance**:
- Success Rate: 85-88% (competitive)
- SPL: 0.78-0.83 (good balance)
- PSC: 0.950-0.965 (excellent, target: >0.95)
- Human Collision Rate: <5% (safety-critical)

---

**Document End**
