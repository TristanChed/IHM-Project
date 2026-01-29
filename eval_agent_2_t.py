import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import sys
import math

# --- 1. CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Comparaison Finale sur : {device}")

# --- 2. ARCHITECTURES ---

class SimpleChessNet(nn.Module):
    def __init__(self):
        super(SimpleChessNet, self).__init__()
        # Architecture Boosted
        self.conv1 = nn.Conv2d(12, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 1)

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

def clean_state_dict(state_dict):
    """
    Nettoie les clés du dictionnaire de poids si le modèle a été compilé.
    Retire le préfixe '_orig_mod.' ajouté par torch.compile().
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("_orig_mod.", "")
        new_state_dict[new_key] = v
    return new_state_dict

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

# --- 4. STRATÉGIES DE DÉCISION ---

def get_best_move_simple(net, board):
    # Sécurité Mat
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate(): board.pop(); return move
        board.pop()

    best_move = None
    best_val = -float('inf')
    
    for move in board.legal_moves:
        board.push(move)
        if board.is_game_over(): score = 0
        else:
            t = board_to_tensor(board)
            with torch.no_grad(): val = net(t).item()
            score = -val
        
        if score > best_val:
            best_val = score
            best_move = move
        board.pop()
    
    if best_move is None: return random.choice(list(board.legal_moves))
    return best_move

def get_best_move_mcts_value_only(net, board, num_simulations=50):
    """ MCTS pour Agent 4 (SimpleChessNet) """
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate(): board.pop(); return move
        board.pop()

    class Node:
        def __init__(self, parent=None, move=None):
            self.parent = parent; self.move = move
            self.children = []; self.visits = 0; self.value_sum = 0
            self.untried = list(board.legal_moves) if parent is None else []

    root = Node(parent=None); root.untried = list(board.legal_moves)
    C = 1.41 

    for _ in range(num_simulations):
        node = root; sim_board = board.copy()
        
        # Select
        while node.children and not node.untried:
            node = max(node.children, key=lambda c: 
                       (-c.value_sum / (c.visits + 1e-5)) + 
                       C * math.sqrt(math.log(node.visits + 1) / (c.visits + 1e-5)))
            sim_board.push(node.move)
            
        # Expand
        if node.untried:
            m = node.untried.pop(); sim_board.push(m)
            child = Node(parent=node, move=m)
            child.untried = list(sim_board.legal_moves)
            node.children.append(child); node = child
            
        # Evaluate (Value Only)
        value = 0
        if sim_board.is_game_over():
            res = sim_board.result()
            if res == "1-0": value = 1 if sim_board.turn == chess.WHITE else -1
            elif res == "0-1": value = 1 if sim_board.turn == chess.BLACK else -1
        else:
            t = board_to_tensor(sim_board)
            with torch.no_grad(): value = net(t).item()
        
        # Backprop
        while node:
            node.visits += 1; node.value_sum += value
            node = node.parent; value = -value

    if not root.children: return random.choice(list(board.legal_moves))
    return max(root.children, key=lambda c: c.visits).move

def get_best_move_mcts_alpha(net, board, num_simulations=50):
    """
    MCTS pour Agent 5 (AlphaNet) - VERSION CORRIGÉE (.detach())
    """
    # 1. Sécurité Mat Immédiat
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate(): 
            board.pop(); return move
        board.pop()

    class NodeAlpha:
        def __init__(self, parent=None, prior=0):
            self.parent = parent
            self.children = {}
            self.visits = 0
            self.value_sum = 0
            self.prior = prior
            
        def value(self): 
            return self.value_sum / (self.visits if self.visits > 0 else 1)

    # --- RACINE ---
    root = NodeAlpha()
    t = board_to_tensor(board)
    
    with torch.no_grad(): 
        pi, v = net(t)
    
    # CORRECTION ICI : .detach() ajouté
    policy = torch.exp(pi).detach().cpu().numpy()[0]
    
    for move in board.legal_moves:
        root.children[move] = NodeAlpha(parent=root, prior=policy[encode_move(move)])

    # --- SIMULATIONS ---
    for _ in range(num_simulations):
        node = root
        sim_board = board.copy()
        
        # A. SELECT
        while len(node.children) > 0:
            best_score = -float('inf')
            best_move = None
            best_child = None
            
            for m, c in node.children.items():
                # Formule PUCT
                u = 1.0 * c.prior * math.sqrt(node.visits) / (1 + c.visits)
                score = -c.value() + u # Vue adversaire
                
                if score > best_score:
                    best_score = score
                    best_move = m
                    best_child = c
            
            if best_child is None: break
            sim_board.push(best_move)
            node = best_child
        
        # B. EXPAND & EVALUATE
        value = 0
        if sim_board.is_game_over():
            res = sim_board.result()
            if res == "1-0": value = 1 if sim_board.turn == chess.WHITE else -1
            elif res == "0-1": value = 1 if sim_board.turn == chess.BLACK else -1
        else:
            t_sim = board_to_tensor(sim_board)
            with torch.no_grad(): 
                pi_sim, v_sim = net(t_sim)
            
            value = v_sim.item()
            
            # CORRECTION ICI : .detach() et on utilise pi_sim calculé juste au dessus
            # (Plus besoin de rappeler net(t_sim))
            policy_sim = torch.exp(pi_sim).detach().cpu().numpy()[0]
            
            for m in sim_board.legal_moves:
                node.children[m] = NodeAlpha(parent=node, prior=policy_sim[encode_move(m)])
        
        # C. BACKPROP
        while node: 
            node.value_sum += value
            node.visits += 1
            node = node.parent
            value = -value

    if not root.children: return random.choice(list(board.legal_moves))
    
    # On choisit le coup le plus visité
    return max(root.children.items(), key=lambda i: i[1].visits)[0]
# --- 5. MAIN ---

def play_match_vs_random(agent_net, agent_type, n_games=100, name="Agent"):
    wins = 0; draws = 0; losses = 0
    print(f"\n⚡ {name} vs Random Bot ({n_games} parties)...")
    
    for i in range(n_games):
        board = chess.Board()
        agent_color = chess.WHITE if i % 2 == 0 else chess.BLACK
        
        while not board.is_game_over():
            if board.turn == agent_color:
                if agent_type == 'simple': 
                    move = get_best_move_simple(agent_net, board)
                elif agent_type == 'mcts': 
                    move = get_best_move_mcts_value_only(agent_net, board, num_simulations=50)
                elif agent_type == 'alpha':
                    move = get_best_move_mcts_alpha(agent_net, board, num_simulations=50)
            else:
                move = random.choice(list(board.legal_moves))
            
            board.push(move)
            if len(board.move_stack) > 200: break
            
        res = board.result()
        if len(board.move_stack) > 200 or res == "1/2-1/2" or res == "*": draws += 1
        elif res == "1-0":
            if agent_color == chess.WHITE: wins += 1
            else: losses += 1
        elif res == "0-1":
            if agent_color == chess.BLACK: wins += 1
            else: losses += 1
            
        sys.stdout.write(f"\r   Match {i+1}/{n_games} | Win: {wins} | Draw: {draws} | Loss: {losses}")
        sys.stdout.flush()
    print("")
    return wins, draws, losses

if __name__ == "__main__":
    agents = [
                ("Algo 1 (Vs Random)", "saved_models_2/algo1_vs_random_Pol2.pth", "simple"),
        ("Algo 2 (Self-Play)", "saved_models_2/algo2_selfplay_naive_Pol2.pth", "simple"),
        ("Algo 3 (DQN)",       "saved_models_2/algo3_dqn_buffer_Pol2.pth", "simple"),
        ("Algo 4 (MCTS Multi)", "saved_models_2/algo4_mcts_value_Pol2.pth", "mcts"),
        ("Algo 5 (AlphaZero Multi)", "saved_models_2/algo5_alphazero_Pol2.pth", "alpha"),
    ]
    
    results = []
    print("COMPARATIF FINAL DES GÉNÉRATIONS (FIXED)")
    print("========================================")
    
    for name, path, type_net in agents:
        if not os.path.exists(path):
            print(f"⚠️ Manquant: {path}")
            continue
            
        try:
            # 1. Choix de la classe
            if type_net == 'alpha':
                net = AlphaNet().to(device)
            else:
                # 'simple' ET 'mcts' utilisent SimpleChessNet
                net = SimpleChessNet().to(device)
            
            # 2. Chargement sécurisé (Nettoyage _orig_mod)
            state_dict = torch.load(path, map_location=device)
            clean_dict = clean_state_dict(state_dict)
            net.load_state_dict(clean_dict)
            
            net.eval()
            
            w, d, l = play_match_vs_random(net, type_net, n_games=100, name=name)
            win_rate = (w / (w+d+l)) * 100
            results.append((name, w, d, l, win_rate))
            
        except Exception as e:
            print(f"\n❌ Erreur sur {name}: {e}")

    print("\n\n📊 RÉSULTATS FINAUX")
    print(f"{'AGENT':<25} | {'WIN':<5} | {'DRAW':<5} | {'LOSS':<5} | {'WIN RATE':<8}")
    print("-" * 65)
    for name, w, d, l, rate in results:
        print(f"{name:<25} | {w:<5} | {d:<5} | {l:<5} | {rate:.1f}%")
    print("=" * 65)