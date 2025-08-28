# Train/train_actor_critic.py
import os, copy, random, numpy as np, torch

from Multi_Soft_ACTOR.Environments.env import MaxOfTwoQuadraticsEnv
from Multi_Soft_ACTOR.Networks.SoftQnetwork import SoftQNetwork
from Multi_Soft_ACTOR.Networks.Actor import GaussianTanhActor
from Multi_Soft_ACTOR.Update.Soft_Q_Critic import update_critics_sac, soft_update
from Multi_Soft_ACTOR.Update.Actor_update import update_actor_sac
from Multi_Soft_ACTOR.replay_buffers.replay_buffer import ReplayBuffer

# ------------- reproducibility & device -------------
SEED = 30
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------- hyper-params -------------
GAMMA        = 0.99
BATCH_SIZE   = 32
WARMUP_STEPS = 1_000
EPOCHS       = 150
STEPS_PER_EP = 100
POLYAK_TAU   = 0.001

# α（温度）退火：100→115 epoch，1.0→0.001
ALPHA_START, ALPHA_END = 1.0, 0.001
ANNEAL_BEGIN, ANNEAL_DUR = 100, 15
def current_alpha(epoch: int) -> float:
    if epoch < ANNEAL_BEGIN: return ALPHA_START
    if epoch >= ANNEAL_BEGIN + ANNEAL_DUR: return ALPHA_END
    frac = (epoch - ANNEAL_BEGIN) / ANNEAL_DUR
    return ALPHA_START + frac * (ALPHA_END - ALPHA_START)

# ------------- env & nets -------------
env = MaxOfTwoQuadraticsEnv()
obs_dim, act_dim = 2, 2

# Double-Q + targets
q1 = SoftQNetwork(obs_dim, act_dim).to(device)
q2 = SoftQNetwork(obs_dim, act_dim).to(device)
tq1 = copy.deepcopy(q1).eval().requires_grad_(False)
tq2 = copy.deepcopy(q2).eval().requires_grad_(False)
q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)

# Two Gaussian actors (each sees its own obs scalar)
actor1 = GaussianTanhActor(obs_dim=1, act_dim=1).to(device)
actor2 = GaussianTanhActor(obs_dim=1, act_dim=1).to(device)
opt_a1  = torch.optim.Adam(actor1.parameters(), lr=3e-4)
opt_a2  = torch.optim.Adam(actor2.parameters(), lr=3e-4)

replay = ReplayBuffer(capacity=200_000)
os.makedirs("logs", exist_ok=True)

# ------------- 0) warm-up -------------
print("[warm-up] collecting 1000 transitions via un-trained Gaussian actors …")
state = env.reset()
warmup_actions = []
for _ in range(WARMUP_STEPS):
    with torch.no_grad():
        s1 = torch.tensor([[state[0]]], device=device)
        s2 = torch.tensor([[state[1]]], device=device)
        a1, _ = actor1(s1, deterministic=False, with_logprob=False)
        a2, _ = actor2(s2, deterministic=False, with_logprob=False)
        a = [a1.item(), a2.item()]
    warmup_actions.append(a)
    next_state, reward, done, _ = env.step(a)
    replay.add(state, a, reward, next_state, done)
    state = env.reset() if done else next_state
np.save("logs/warmup_actions_sac.npy", np.array(warmup_actions))
print(f"✓ warm-up finished, replay size = {len(replay)}")

# ------------- 1) training -------------
epoch_rewards = []
state = env.reset()

for epoch in range(1, EPOCHS + 1):
    alpha_now = current_alpha(epoch)
    ep_ret = 0.0
    executed = []

    for _ in range(STEPS_PER_EP):
        # act
        with torch.no_grad():
            s1 = torch.tensor([[state[0]]], device=device)
            s2 = torch.tensor([[state[1]]], device=device)
            a1, _ = actor1(s1, deterministic=False, with_logprob=False)
            a2, _ = actor2(s2, deterministic=False, with_logprob=False)
            a = [a1.item(), a2.item()]
        executed.append(a)

        # env step + store
        next_state, reward, done, _ = env.step(a)
        replay.add(state, a, reward, next_state, done)
        state = env.reset() if done else next_state
        ep_ret += reward

        # updates
        if len(replay) >= BATCH_SIZE:
            obs_b, act_b, r_b, next_b, done_b = replay.sample(BATCH_SIZE)
            obs_b, act_b = obs_b.to(device), act_b.to(device)
            r_b, next_b, done_b = r_b.to(device), next_b.to(device), done_b.to(device)

            # critics
            _ = update_critics_sac(q1, q2, tq1, tq2, q_opt,
                                   actor1, actor2,
                                   obs_b, act_b, r_b, next_b, done_b,
                                   alpha=alpha_now, gamma=GAMMA)
            # actors (alternate)
            _ = update_actor_sac(0, actor1, actor2, q1, q2, opt_a1, obs_b, alpha=alpha_now)
            _ = update_actor_sac(1, actor2, actor1, q1, q2, opt_a2, obs_b, alpha=alpha_now)

            # target soft-update
            from Multi_Soft_ACTOR.Update.Soft_Q_Critic import soft_update as _soft
            _soft(q1, tq1, POLYAK_TAU); _soft(q2, tq2, POLYAK_TAU)

    avg_r = ep_ret / STEPS_PER_EP
    epoch_rewards.append(avg_r)

    exec_arr = np.array(executed)
    a1m, a2m = exec_arr.mean(0); a1s, a2s = exec_arr.std(0)
    print(f"[SAC] Epoch {epoch:03d} | α {alpha_now:.3f} | AvgR {avg_r:+.3f} "
          f"| a1={a1m:+.2f}±{a1s:.2f} | a2={a2m:+.2f}±{a2s:.2f}")

    np.save(f"logs/exec_actions_sac_epoch{epoch:03d}.npy", exec_arr)

np.save("logs/epoch_rewards_sac.npy", np.array(epoch_rewards))
print("SAC training finished.")
