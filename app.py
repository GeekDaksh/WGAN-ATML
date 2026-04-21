import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import io

# ── Must match your original notebook exactly ─────────────────────────────────
LATENT_DIM  = 128
IMAGE_SIZE  = 32
CHANNELS    = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ── Generator (identical to your notebook) ────────────────────────────────────
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.ReLU(True),
            nn.Linear(1024, CHANNELS * IMAGE_SIZE * IMAGE_SIZE),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.net(z)
        img = img.view(z.size(0), CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
        return img


# ── Critic (identical to your notebook) ──────────────────────────────────────
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CHANNELS * IMAGE_SIZE * IMAGE_SIZE, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1)
        )

    def forward(self, img):
        x = img.view(img.size(0), -1)
        return self.net(x)


# ── Load models (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_models(gen_path, critic_path):
    G = Generator().to(device)
    G.load_state_dict(torch.load(gen_path, map_location=device))
    G.eval()

    D = Critic().to(device)
    D.load_state_dict(torch.load(critic_path, map_location=device))
    D.eval()

    return G, D


# ── Generate images ───────────────────────────────────────────────────────────
def generate_images(G, n_images, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    with torch.no_grad():
        z = torch.randn(n_images, LATENT_DIM).to(device)
        imgs = G(z).cpu().numpy()
    imgs = (imgs + 1) / 2  # [-1,1] → [0,1]
    imgs = imgs.transpose(0, 2, 3, 1)  # (N,C,H,W) → (N,H,W,C)
    imgs = np.clip(imgs, 0, 1)
    return imgs


def make_grid(imgs, cols=4):
    n = len(imgs)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    fig.patch.set_facecolor("#0e1117")
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        ax.set_facecolor("#0e1117")
        if i < n:
            ax.imshow(imgs[i])
        ax.axis("off")
    plt.tight_layout(pad=0.4)
    return fig


# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="WGAN Generator", page_icon="🖼️", layout="centered")
st.title("🖼️ WGAN — CIFAR-10 Image Generator")
st.caption("Generates fake images using your trained Wasserstein GAN")
st.divider()

with st.sidebar:
    st.header("⚙️ Settings")

    gen_path    = st.text_input("Generator .pth path", value="wgan_generator.pth")
    critic_path = st.text_input("Critic .pth path",    value="wgan_critic.pth")

    n_images = st.slider("Number of images", min_value=1, max_value=32, value=16)

    use_seed = st.checkbox("Fix random seed")
    seed = st.number_input("Seed", 0, 9999, value=42) if use_seed else None

    st.divider()
    st.markdown(f"**Device:** `{device}`")
    st.markdown("**Classes:** " + ", ".join(CIFAR10_CLASSES))

# Load models
try:
    G, D = load_models(gen_path, critic_path)
    st.success(f"✅ Models loaded successfully")
except FileNotFoundError as e:
    st.error(f"❌ Model file not found: {e}")
    st.info("Make sure `wgan_generator.pth` and `wgan_critic.pth` are in the same folder as this script.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.stop()

# Generate
if st.button("🎲 Generate Images", type="primary", use_container_width=True):
    with st.spinner("Generating..."):
        imgs = generate_images(G, n_images, seed=seed)
        st.session_state["imgs"] = imgs

if "imgs" in st.session_state:
    imgs = st.session_state["imgs"]
    fig = make_grid(imgs, cols=min(4, n_images))
    st.pyplot(fig)
    plt.close(fig)

    # Download
    buf = io.BytesIO()
    fig2 = make_grid(imgs, cols=min(4, n_images))
    fig2.savefig(buf, format="png", bbox_inches="tight", facecolor="#0e1117")
    plt.close(fig2)
    buf.seek(0)
    st.download_button("⬇️ Download as PNG", buf, "wgan_output.png", "image/png")