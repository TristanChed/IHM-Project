import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import sys

# --- 1. CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Evaluation sur : {device}")

# --- 2. ARCHITECTURES (DOIVENT ETRE IDENTIQUES A L'ENTRAINEMENT) ---

class SimpleChessNet(nn.Module):
    def __init__(self):
        super(SimpleChessNet, self).__init__()
        self.conv1 = nn.Conv2d(12, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return torch.tanh(self.fc2(x))

class AlphaNet(nn.Module):
    def __init__(self):
        super(AlphaNet, self).__init__()
        self.conv1 = nn.Conv2d(12, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.p_conv = nn.Conv2d(128, 4, 1)
        self.p_bn = nn.BatchNorm2d(4)
        self.p_fc = nn.Linear(4 * 8 * 8, 4096)
        self.v_conv = nn.Conv2d(128, 2, 1)
        self.v_bn = nn.BatchNorm2d(2)
        self.v_fc1 = nn.Linear(2 * 8 * 8, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        p = F.relu(self.p_bn(self.p_conv(x)))
        p = p.view(p.size(0), -1)
        p = F.log_softmax(self.p_fc(p), dim=1)
        v = F.relu(self.v_bn(self.v_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))
        return p, v

# --- 3. UTILITAIRES ---

def board_to_tensor(board):
    us = board.turn
    piece_to_layer = {
        chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
        chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5
    }
    matrix = np.zeros((12, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row, col = divmod(square, 8)
        if us == chess.BLACK:
            row = 7 - row
            col = 7 - col
        if piece.color == us:
            layer = piece_to_layer[piece.piece_type]
        else:
            layer = piece_to_layer[piece.piece_type] + 6
        matrix[layer, row, col] = 1.0
    return torch.tensor(matrix).unsqueeze(0).to(device)

def encode_move(move):
    return move.from_square * 64 + move.to_square

def decode_move(index, board):
    f = index // 64
    t = index % 64
    return chess.Move(f, t)

# --- 4. LOGIQUE DE JEU DES AGENTS ---

# ... (Gardes les imports et la définition des classes SimpleChessNet et AlphaNet comme avant) ...
# ... (Gardes board_to_tensor, encode_move, decode_move) ...

# --- CORRECTION MAJEURE ICI ---

def get_best_move_simple(net, board):
    """
    Choisit le meilleur coup en vérifiant d'abord les mats (Règles),
    puis en utilisant le réseau (Intuition).
    """
    best_move = None
    best_val = -float('inf')
    
    legal_moves = list(board.legal_moves)
    if not legal_moves: return None

    # 1. Vérification Tactique Immédiate (Mat en 1 coup)
    # C'est indispensable car le réseau ne reconnait pas toujours les positions de mat terminales
    for move in legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move # VICTOIRE IMMÉDIATE
        board.pop()

    # 2. Évaluation Positionnelle (Si pas de mat immédiat)
    for move in legal_moves:
        board.push(move)
        
        # Si le coup mène à un pat (match nul) ou autre fin
        if board.is_game_over():
            # Si c'est nul, le score est 0. 
            # Si on domine (score réseau > 0.5), on évite le nul. Sinon on le prend.
            score = 0
        else:
            # Évaluation classique
            t = board_to_tensor(board)
            with torch.no_grad():
                # Le réseau donne la note pour le joueur DONT C'EST LE TOUR (l'adversaire)
                # S'il donne 0.9 (très bon pour l'adversaire), c'est -0.9 pour nous.
                val = net(t).item()
            score = -val 
        
        if score > best_val:
            best_val = score
            best_move = move
            
        board.pop()
        
    return best_move

def get_best_move_alpha(net, board):
    """
    Pour AlphaZero, on se fie à la Policy, mais on filtre aussi les mats évidents
    pour éviter les blunders stupides en début d'apprentissage.
    """
    # 1. Vérification Mat en 1 (Optionnel mais recommandé pour les faibles niveaux)
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move
        board.pop()

    # 2. Utilisation du Réseau
    t = board_to_tensor(board)
    with torch.no_grad():
        pi, v = net(t)
    
    legal_moves = list(board.legal_moves)
    legal_indices = [encode_move(m) for m in legal_moves]
    
    probs = torch.exp(pi).cpu().numpy()[0]
    
    mask = np.zeros(4096)
    mask[legal_indices] = 1
    masked_probs = probs * mask
    
    if masked_probs.sum() == 0:
        return random.choice(legal_moves)
    
    best_idx = np.argmax(masked_probs)
    return decode_move(best_idx, board)

# --- MOTEUR DE JEU ---

def play_match(agent_net, agent_type, n_games=100):
    wins = 0
    draws = 0
    losses = 0
    
    print(f"   Jouera {n_games} parties...")
    
    for i in range(n_games):
        board = chess.Board()
        # On force l'agent à jouer les Blancs pour la moitié, Noirs pour l'autre
        agent_color = chess.WHITE if i % 2 == 0 else chess.BLACK
        
        while not board.is_game_over():
            if board.turn == agent_color:
                # Agent
                if agent_type == 'simple':
                    move = get_best_move_simple(agent_net, board)
                else:
                    move = get_best_move_alpha(agent_net, board)
            else:
                # Random Bot
                move = random.choice(list(board.legal_moves))
            
            board.push(move)
            
            # Sécurité anti-boucle infinie (Bot aléatoire vs Agent stupide = très long)
            if len(board.move_stack) > 200:
                break # Arrêt forcé -> Draw
            
        # Résultat
        res = board.result()
        # Gestion du cas "Arrêt forcé" ou "Nulle"
        if len(board.move_stack) > 200 or res == "1/2-1/2" or res == "*":
            draws += 1
        elif res == "1-0":
            if agent_color == chess.WHITE: wins += 1
            else: losses += 1
        elif res == "0-1":
            if agent_color == chess.BLACK: wins += 1
            else: losses += 1
            
        sys.stdout.write(f"\r   Partie {i+1}/{n_games} | Win: {wins} | Loss: {losses} | Draw: {draws}")
        sys.stdout.flush()
        
    print("")
    return wins, draws, losses

# ... (Le reste du bloc __main__ reste identique au script précédent) ...

# --- 6. MAIN ---

if __name__ == "__main__":
    
    # Liste des modèles à tester (Nom, Fichier, Type)
    models_to_eval = [
        ("Algo 1 (Vs Random)", "saved_models_1/algo1_vs_random_Pol1.pth", "simple"),
        ("Algo 2 (Self-Play)", "saved_models_1/algo2_selfplay_naive_Pol1.pth", "simple"),
        ("Algo 3 (DQN Buffer)", "saved_models_1/algo3_dqn_buffer_Pol1.pth", "simple"),
        ("Algo 4a (MCTS Value)", "saved_models_1/algo4a_mcts_value_Pol1.pth", "simple"),
        ("Algo 4b (MCTS High)", "saved_models_1/algo4b_mcts_high_explore_Pol1.pth", "simple"),
        ("Algo 5a (AlphaZero)",  "saved_models_1/algo5a_alphazero_Pol1.pth", "alpha"),
        ("Algo 5b (AlphaHigh)", "saved_models_1/algo5b_alphazero_high_explore_Pol1.pth", "alpha"),
    ]

    # models_to_eval = [
    #     ("Algo 1 (Vs Random)", "saved_models_1/algo1_vs_random.pth", "simple"),
    #     ("Algo 2 (Self-Play)", "saved_models_1/algo2_selfplay_naive.pth", "simple"),
    #     ("Algo 3 (DQN Buffer)", "saved_models_1/algo3_dqn_buffer.pth", "simple"),
    #     ("Algo 4 (MCTS Value)", "saved_models_1/algo4_mcts_value.pth", "simple"),
    #     ("Algo 5 (AlphaZero)",  "saved_models_1/algo5_alphazero.pth", "alpha"),
    # ]
    
    results_table = []

    print("\n🏆 DÉBUT DU GRAND TOURNOI D'ÉVALUATION 🏆")
    print("Chaque agent va jouer contre un Bot Aléatoire.")
    
    for name, path, model_type in models_to_eval:
        if not os.path.exists(path):
            print(f"\n⚠️ Fichier introuvable : {path}. On passe.")
            continue
            
        print(f"\n🔹 Evaluation de : {name}")
        
        # Chargement du modèle
        try:
            if model_type == 'simple':
                net = SimpleChessNet().to(device)
            else:
                net = AlphaNet().to(device)
            
            net.load_state_dict(torch.load(path, map_location=device))
            net.eval() # Mode évaluation (désactive Dropout/BatchNorm stat update)
            
            # Jeu
            w, d, l = play_match(net, model_type, n_games=100) # 50 parties pour aller vite (met 100 ou 200 pour précision)
            
            total = w + d + l
            win_rate = (w / total) * 100
            no_loss_rate = ((w + d) / total) * 100
            
            results_table.append((name, w, d, l, win_rate))
            
        except Exception as e:
            print(f"Erreur lors du chargement/jeu : {e}")

    # --- AFFICHAGE DU TABLEAU FINAL ---
    print("\n\n" + "="*65)
    print(f"{'AGENT':<25} | {'WIN':<5} | {'DRAW':<5} | {'LOSS':<5} | {'WIN RATE':<8}")
    print("-" * 65)
    
    for name, w, d, l, rate in results_table:
        print(f"{name:<25} | {w:<5} | {d:<5} | {l:<5} | {rate:.1f}%")
        
    print("="*65)
    print("Note : Un Win Rate > 50% signifie qu'il bat le hasard.")
    print("       Un Win Rate > 90% signifie qu'il a compris les règles de base.")