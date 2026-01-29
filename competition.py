import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import sys
import math
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🏟️  TOURNOI DES GÉNÉRATIONS sur : {device}")

# --- 2. ARCHITECTURES ---

# A. ANCIENNE GÉNÉRATION (PRE-BOOST)
class Net_Small(nn.Module):
    def __init__(self):
        super(Net_Small, self).__init__()
        self.conv1 = nn.Conv2d(12, 32, 3, padding=1) # 32 filtres
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 1)
    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x)); return torch.tanh(self.fc2(x))

# B. NOUVELLE GÉNÉRATION (BOOSTED / MULTI)
class Net_Large(nn.Module):
    def __init__(self):
        super(Net_Large, self).__init__()
        self.conv1 = nn.Conv2d(12, 64, 3, padding=1) # 64 filtres
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 1)
    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x)); return torch.tanh(self.fc2(x))

class AlphaNet(nn.Module):
    def __init__(self):
        super(AlphaNet, self).__init__()
        self.conv1 = nn.Conv2d(12, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.p_conv = nn.Conv2d(128, 4, 1); self.p_bn = nn.BatchNorm2d(4)
        self.p_fc = nn.Linear(4 * 8 * 8, 4096)
        self.v_conv = nn.Conv2d(128, 2, 1); self.v_bn = nn.BatchNorm2d(2)
        self.v_fc1 = nn.Linear(2 * 8 * 8, 64); self.v_fc2 = nn.Linear(64, 1)
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x)))
        p = F.relu(self.p_bn(self.p_conv(x))); p = p.view(p.size(0), -1)
        p = F.log_softmax(self.p_fc(p), dim=1)
        v = F.relu(self.v_bn(self.v_conv(x))); v = v.view(v.size(0), -1)
        v = F.relu(self.v_fc1(v)); v = torch.tanh(self.v_fc2(v))
        return p, v

# --- 3. UTILITAIRES ---
def clean_state_dict(state_dict):
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

def board_to_tensor(board):
    us = board.turn
    piece_to_layer = {chess.PAWN:0, chess.KNIGHT:1, chess.BISHOP:2, chess.ROOK:3, chess.QUEEN:4, chess.KING:5}
    matrix = np.zeros((12, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row, col = divmod(square, 8)
        if us == chess.BLACK: row = 7 - row; col = 7 - col
        layer = piece_to_layer[piece.piece_type] + (0 if piece.color == us else 6)
        matrix[layer, row, col] = 1.0
    return torch.tensor(matrix).unsqueeze(0).to(device)

def encode_move(move): return move.from_square * 64 + move.to_square

# --- 4. STRATÉGIES DE JEU ---

def get_policy_prob(p_vec, move, turn):
    """
    Récupère la proba du coup 'move'. Si c'est aux NOIRS, on inverse le coup
    pour lire la bonne case dans le vecteur de Policy (qui est vue des Blancs).
    """
    if turn == chess.BLACK:
        # On inverse le coup (0->63, etc.) pour matcher la vue du réseau
        from_sq = 63 - move.from_square
        to_sq = 63 - move.to_square
        # On recrée le coup relatif
        rel_move = chess.Move(from_sq, to_sq, promotion=move.promotion)
        return p_vec[encode_move(rel_move)]
    else:
        # Pour les Blancs, c'est direct
        return p_vec[encode_move(move)]

# --- FONCTIONS DE DÉCISION CORRIGÉES ---

def get_move_simple(net, board): # Pour Agents 1, 2, 3
    # 1. Mat immédiat
    for m in board.legal_moves:
        board.push(m)
        if board.is_checkmate(): 
            board.pop(); return m
        board.pop()

    best_v = -float('inf')
    best_m = None
    
    # 2. Recherche prof 1
    for m in board.legal_moves:
        board.push(m)
        if board.is_game_over(): 
            sc = 0
        else:
            t = board_to_tensor(board)
            with torch.no_grad(): 
                output = net(t)
            
            # --- FIX COMPATIBILITÉ ---
            if isinstance(output, tuple): sc = -output[1].item() # Si AlphaNet
            else: sc = -output.item() # Si SimpleNet
            
        if sc > best_v: 
            best_v = sc; best_m = m
        board.pop()
        
    return best_m if best_m else random.choice(list(board.legal_moves))


def get_move_mcts_value(net, board, sims=50): # Pour Agent 4
    # 1. Mat immédiat
    for m in board.legal_moves:
        board.push(m)
        if board.is_checkmate(): 
            board.pop(); return m
        board.pop()

    class Node:
        def __init__(self, parent=None, move=None):
            self.p = parent; self.m = move
            self.c = []; self.n = 0; self.w = 0
            self.u = list(board.legal_moves) if parent is None else []

    root = Node(); root.u = list(board.legal_moves)
    
    for _ in range(sims):
        node = root; sb = board.copy()
        
        # Select
        while node.c and not node.u:
            # UCT Classique
            node = max(node.c, key=lambda c: (-c.w/(c.n+1e-5)) + 1.41*math.sqrt(math.log(node.n+1)/(c.n+1e-5)))
            sb.push(node.m)
            
        # Expand
        if node.u:
            m = node.u.pop(); sb.push(m)
            ch = Node(node, m); ch.u = list(sb.legal_moves)
            node.c.append(ch); node = ch
            
        # Evaluate
        val = 0
        if sb.is_game_over(): 
            # Gestion précise du résultat
            res = sb.result()
            if res == "1-0": val = 1 if sb.turn == chess.WHITE else -1
            elif res == "0-1": val = 1 if sb.turn == chess.BLACK else -1
            else: val = 0
        else:
            t = board_to_tensor(sb)
            with torch.no_grad(): output = net(t)
            
            # --- FIX COMPATIBILITÉ ---
            if isinstance(output, tuple): val = output[1].item()
            else: val = output.item()
            
        # Backprop
        while node: 
            node.n += 1; node.w += val
            node = node.p; val = -val
            
    if not root.c: return random.choice(list(board.legal_moves))
    # Pas besoin de rotation ici car root.c stocke des coups réels
    return max(root.c, key=lambda c: c.n).m


def get_move_alpha(net, board, sims=50): # Pour Agent 5
    # 1. Mat immédiat
    for m in board.legal_moves:
        board.push(m)
        if board.is_checkmate(): board.pop(); return m
        board.pop()

    class ANode:
        def __init__(self, parent=None, move=None, prior=0): 
            self.p = parent; self.m = move
            self.c = {}; self.n = 0; self.w = 0; self.prior = prior
        def val(self): return self.w/(self.n or 1)

    root = ANode()
    t = board_to_tensor(board)
    with torch.no_grad(): pi, _ = net(t)
    
    # On détache pour éviter les erreurs de gradient
    p_vec = torch.exp(pi).detach().cpu().numpy()[0]
    
    # --- EXPANSION RACINE AVEC CORRECTION MIROIR ---
    for m in board.legal_moves: 
        # C'est ici qu'on corrige la cécité des Noirs !
        prob = get_policy_prob(p_vec, m, board.turn)
        root.c[m] = ANode(parent=root, move=m, prior=prob)
    
    for _ in range(sims):
        node = root; sb = board.copy()
        
        # A. SELECT
        while node.c:
            bm = None; bsc = -float('inf'); bc = None
            for m, c in node.c.items():
                # PUCT (On booste l'exploration à 4.0 pour éviter les nuls)
                sc = -c.val() + 4.0 * c.prior * math.sqrt(node.n) / (1 + c.n)
                if sc > bsc: bsc = sc; bm = m; bc = c
            
            # Si on tombe sur une feuille non développée, on arrête
            if bc is None: break
            sb.push(bm); node = bc
        
        # B. EXPAND & EVALUATE
        val = 0
        if sb.is_game_over(): 
            res = sb.result()
            if res == "1-0": val = 1 if sb.turn == chess.WHITE else -1
            elif res == "0-1": val = 1 if sb.turn == chess.BLACK else -1
        else:
            t2 = board_to_tensor(sb)
            with torch.no_grad(): pi2, v2 = net(t2)
            val = v2.item() # Value Head
            
            # Expansion des enfants
            pv2 = torch.exp(pi2).detach().cpu().numpy()[0]
            for m in sb.legal_moves: 
                prob = get_policy_prob(pv2, m, sb.turn) # Correction Miroir ici aussi
                node.c[m] = ANode(parent=node, move=m, prior=prob)
        
        # C. BACKPROPAGATION (CORRIGÉE)
        while node: 
            node.w += val; node.n += 1
            node = node.p; val = -val 
            
    if not root.c: return random.choice(list(board.legal_moves))
    # On renvoie le coup le plus visité (c'est un coup réel, donc pas besoin de rotation finale)
    return max(root.c.items(), key=lambda i: i[1].n)[0]
# --- 5. MOTEUR DU TOURNOI ---

def play_match(netA, typeA, netB, typeB, games=10):
    winsA = 0
    winsB = 0
    
    for i in range(games):
        board = chess.Board()
        white_is_A = (i % 2 == 0)
        
        while not board.is_game_over():
            if len(board.move_stack) > 150: break 
            
            is_turn_A = (board.turn == chess.WHITE and white_is_A) or (board.turn == chess.BLACK and not white_is_A)
            
            curr_net  = netA if is_turn_A else netB
            curr_type = typeA if is_turn_A else typeB
            
            # Appel de la stratégie (Value-Only pour MCTS et Alpha ici pour éviter les bugs)
            if curr_type == 'simple': m = get_move_simple(curr_net, board)
            else: m = get_move_mcts_value(curr_net, board, sims=40)
            
            board.push(m)
        
        res = board.result()
        
        # LOGIQUE VICTOIRE PURE
        if res == "1-0":
            if white_is_A: winsA += 1
            else: winsB += 1
        elif res == "0-1":
            if white_is_A: winsB += 1
            else: winsA += 1
        # Les nuls (1/2-1/2 ou arrêt forcé) ne font rien.
        
        sys.stdout.write(f".")
        sys.stdout.flush()

        # Dans play_match ou ta boucle de jeu
        if board.is_game_over():
            if len(board.move_stack) < 10:
                print(f"ALERTE: Partie très courte ! Résultat: {board.result()}")
    
    return winsA, winsB
# --- 6. MAIN ---

if __name__ == "__main__":
    # LISTE DES PARTICIPANTS
    # Format: (Nom Affiche, Chemin Fichier, Architecture, Stratégie)
    # Architecture: 'small' (32 filters) ou 'large' (64 filters)
    # Strategie: 'simple', 'mcts' (Value), 'alpha'
    
    competitors = [
        # --- ANCIENNE GENERATION ---
                ("Agent 5a P1 (AlphaZero)",  "saved_models_1/algo5a_alphazero_Pol1.pth", "small", "alpha"),

        ("Agent 1 P1 (Vs Random)", "saved_models_1/algo1_vs_random_Pol1.pth", "small", "simple"),
        ("Agent 2 P1 (Self-Play)", "saved_models_1/algo2_selfplay_naive_Pol1.pth","small",  "simple"),
        ("Agent 3 P1 (DQN)", "saved_models_1/algo3_dqn_buffer_Pol1.pth","small",  "simple"),
        ("Agent 4a P1 (MCTS)", "saved_models_1/algo4a_mcts_value_Pol1.pth", "small", "simple"),
        ("Agent 4b P1 (MCTS High)", "saved_models_1/algo4b_mcts_high_explore_Pol1.pth", "small", "simple"),
        ("Agent 5b P1 (AlphaHigh)", "saved_models_1/algo5b_alphazero_high_explore_Pol1.pth","small",  "alpha"),
        # --- NOUVELLE GENERATION (Boosted/Multi) ---
        ("Agent 1 P2 (Vs Random)", "saved_models_2/algo1_vs_random_Pol2.pth", "large", "simple"),
        ("Agent 2 P2 (Self-Play)", "saved_models_2/algo2_selfplay_naive_Pol2.pth", "large", "simple"),
        ("Agent 3 P2 (DQN)",       "saved_models_2/algo3_dqn_buffer_Pol2.pth","large",  "simple"),
        ("Agent 4 P2 (MCTS)", "saved_models_2/algo4_mcts_value_Pol2.pth", "large", "mcts"),
        ("Agent 5 P2 (AlphaZero)", "saved_models_2/algo5_alphazero_Pol2.pth", "large", "alpha"),
    ]
    # Chargement des modèles
    models = []
    print("\nChargement des agents...")
    for name, path, arch, strat in competitors:
        if not os.path.exists(path):
            print(f"⚠️  Introuvable: {path}"); continue
            
        if arch == 'small': net = Net_Small().to(device)
        elif arch == 'large': net = Net_Large().to(device)
        elif arch == 'alpha': net = AlphaNet().to(device)
        else: net = Net_Large().to(device)
        
        # Cas spécial AlphaNet architecture si précisé
        if strat == 'alpha': net = AlphaNet().to(device)

        try:
            d = torch.load(path, map_location=device)
            net.load_state_dict(clean_state_dict(d))
            net.eval()
            models.append( (name, net, strat) )
            print(f"✅ {name} chargé.")
        except Exception as e:
            print(f"❌ Erreur {name}: {e}")

    # TOURNOI ROUND ROBIN OPTIMISÉ
    N = len(models)
    results = np.zeros((N, N)) 
    n_games_per_match = 10
    
    print(f"\n🥊 DÉBUT DU TOURNOI ({n_games_per_match} parties par duel)")
    print("NB: Le tableau affiche le nombre de VICTOIRES (les nuls ne comptent pas).")
    
    for i in range(N):
        for j in range(i + 1, N): 
            
            p1_name, p1_net, p1_strat = models[i]
            p2_name, p2_net, p2_strat = models[j]
            
            print(f"\nDuel: {p1_name} vs {p2_name} ", end="")
            
            # On récupère les deux scores de victoires séparément
            wins_p1, wins_p2 = play_match(p1_net, p1_strat, p2_net, p2_strat, games=n_games_per_match)
            
            # On remplit la matrice
            results[i, j] = wins_p1  # Combien de fois i a battu j
            results[j, i] = wins_p2  # Combien de fois j a battu i
            
            print(f" -> {wins_p1} - {wins_p2}")

 # ... (Le début du script reste identique) ...

    # --- 7. SAUVEGARDE ET AFFICHAGE ---

    import matplotlib.pyplot as plt

    def save_results_heatmap(results, models, filename="tournament_results.png"):
        """
        Génère une Heatmap avec une diagonale neutre (Gris clair).
        """
        import matplotlib # Nécessaire pour accéder à colormaps
        
        names = [m[0] for m in models]
        N = len(names)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 1. PRÉPARATION DES DONNÉES (Masquage de la diagonale)
        results_plot = results.copy()
        np.fill_diagonal(results_plot, np.nan)
        
        # 2. CONFIGURATION DE LA COULEUR (CORRECTION ICI)
        # Ancienne méthode (Dépréciée) : plt.cm.get_cmap("RdYlGn").copy()
        # Nouvelle méthode :
        try:
            my_cmap = matplotlib.colormaps["RdYlGn"].copy()
        except AttributeError:
            # Fallback pour les très vieilles versions de matplotlib (<3.5)
            my_cmap = plt.cm.get_cmap("RdYlGn").copy()
            
        my_cmap.set_bad(color='#f0f0f0') # Gris clair pour les NaN (Diagonale)
        
        # Affichage
        im = ax.imshow(results_plot, cmap=my_cmap, vmin=0, vmax=n_games_per_match)
        
        # Axes
        ax.set_xticks(np.arange(N))
        ax.set_yticks(np.arange(N))
        ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticklabels(names)
        
        # Titre
        ax.set_title(f"Nombre de Victoires (sur {n_games_per_match} parties)", fontsize=14, pad=20)
        
        # Remplissage des cases
        for i in range(N):
            for j in range(N):
                if i == j:
                    text = ax.text(j, i, "X", ha="center", va="center", color="black", fontweight="bold", fontsize=12)
                else:
                    score = results[i, j]
                    # Couleur du texte adaptative
                    text_color = "white" if score > n_games_per_match * 0.7 or score < n_games_per_match * 0.3 else "black"
                    text = ax.text(j, i, f"{int(score)}", ha="center", va="center", color=text_color, fontweight="bold")
        
        # Barre de légende
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel("Victoires", rotation=-90, va="bottom")
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        print(f"\n📸 Image sauvegardée sous : {filename}")
        plt.close()

    # --- AFFICHAGE CONSOLE NETTOYÉ ---
    print("\n\n🏆 RÉSULTATS DU TOURNOI")
    print("=" * 80)
    
    # On tronque les noms à 10 caractères pour l'alignement console
    short_names = [m[0][:10] for m in models]
    
    # En-tête
    header = f"{'AGENTS':<12} | " + " | ".join([f"{n:<6}" for n in short_names]) + " | TOTAL"
    print(header)
    print("-" * len(header))
    
    for i in range(N):
        row_str = f"{short_names[i]:<12} | "
        total_wins = 0
        for j in range(N):
            if i == j:
                row_str += f"{'-':^6} | "
            else:
                score = results[i, j]
                total_wins += score
                row_str += f"{score:^6.1f} | "
        
        row_str += f"{total_wins:^6.1f}"
        print(row_str)
        
    print("=" * 80)

    # --- GÉNÉRATION DU GRAPHIQUE ---
    try:
        save_results_heatmap(results, models, "resultats_tournoi.png")
    except Exception as e:
        print(f"Erreur lors de la création du graphique : {e}")