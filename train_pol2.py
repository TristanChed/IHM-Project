import chess
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import math
import matplotlib.pyplot as plt
import datetime
import os
import sys
import time
from torch.utils.tensorboard import SummaryWriter

# --- 1. CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Matériel utilisé : {device}")

if not os.path.exists("saved_models"):
    os.makedirs("saved_models")

# --- 2. UTILITAIRES ---

def save_model(net, filename):
    path = f"saved_models/{filename}"
    torch.save(net.state_dict(), path)
    print(f"\n💾 Modèle sauvegardé sous : {path}")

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

def get_material_score(board):
    """Retourne le score matériel absolu (Blanc - Noir)."""
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    score = 0
    for piece in board.piece_map().values():
        val = vals[piece.piece_type]
        if piece.color == chess.WHITE: score += val
        else: score -= val
    return score

def encode_move(move):
    return move.from_square * 64 + move.to_square

def decode_move(index, board):
    f = index // 64
    t = index % 64
    return chess.Move(f, t)

def get_valid_policy(net, board, temp=1.0):
    t = board_to_tensor(board)
    with torch.no_grad():
        pi_logits, v = net(t)
    legal_moves = list(board.legal_moves)
    legal_indices = [encode_move(m) for m in legal_moves]
    mask = torch.full((1, 4096), float('-inf'), device=device)
    mask[0, legal_indices] = 0
    masked_logits = (pi_logits + mask) / temp
    probs = F.softmax(masked_logits, dim=1).cpu().numpy()[0]
    return probs, v.item()

def print_progress(algo_name, episode, total, loss, win, mat, start_time):
    elapsed = time.time() - start_time
    avg_time_per_ep = elapsed / (episode + 1)
    remaining_eps = total - (episode + 1)
    eta_seconds = int(avg_time_per_ep * remaining_eps)
    eta_str = str(datetime.timedelta(seconds=eta_seconds))
    sys.stdout.write(f"\r[{algo_name}] Ep {episode+1}/{total} | Loss: {loss:.4f} | Win: {win:.1f} | Mat: {mat:.1f} | ETA: {eta_str}   ")
    sys.stdout.flush()

# --- 3. MODÈLES ---
class MCTS_Node_Train:
    def __init__(self, parent=None, prior=0):
        self.parent = parent
        self.children = {} 
        self.visits = 0
        self.value_sum = 0
        self.prior = prior 
        
    def value(self):
        if self.visits == 0: return 0
        return self.value_sum / self.visits

    def uct(self, parent_visits, c_puct=1.5):
        # CORRECTIF CRITIQUE : Inversion du signe de la valeur
        q_value = -self.value() 
        u_value = c_puct * self.prior * math.sqrt(parent_visits) / (1 + self.visits)
        return q_value + u_value

def run_mcts(net, board, simulations, is_alphazero=False, add_noise=False):
    root = MCTS_Node_Train(prior=1)
    
    # Expansion Racine
    legal_moves = list(board.legal_moves)
    if not legal_moves: return None, {}
    
    policy_probs = None
    if is_alphazero:
        t = board_to_tensor(board)
        with torch.no_grad(): p_logits, _ = net(t)
        policy_probs = torch.exp(p_logits).cpu().numpy()[0]
        
        # Ajout de Bruit de Dirichlet (Exploration AlphaZero)
        if add_noise:
            noise = np.random.dirichlet([0.3] * len(legal_moves))
    
    for i, move in enumerate(legal_moves):
        prior = 1.0 / len(legal_moves) # Uniforme pour Algo 4
        if is_alphazero:
            idx = encode_move(move)
            # Mélange prior réseau + bruit (75% réseau / 25% bruit)
            base_p = policy_probs[idx]
            if add_noise:
                prior = 0.75 * base_p + 0.25 * noise[i]
            else:
                prior = base_p
        
        root.children[move] = MCTS_Node_Train(parent=root, prior=prior)

    # Simulations
    for _ in range(simulations):
        node = root
        sim_board = board.copy()
        
        # 1. Selection
        while node.children:
            best_move, best_child = max(node.children.items(), key=lambda item: item[1].uct(node.visits))
            sim_board.push(best_move)
            node = best_child
            
        # 2. Evaluation
        value = 0
        if sim_board.is_game_over():
            res = sim_board.result()
            if res == "1-0": value = 1 if sim_board.turn == chess.WHITE else -1 # Impossible (turn change)
            elif res == "0-1": value = -1 if sim_board.turn == chess.WHITE else 1
            # Ajustement perspective : si je suis le joueur courant et que c'est mat, j'ai perdu.
            # Le coup précédent a mené à cette position.
            # Valeur pour le joueur courant :
            if res == "1-0": val_curr = -1 if sim_board.turn == chess.BLACK else 1
            elif res == "0-1": val_curr = -1 if sim_board.turn == chess.WHITE else 1
            else: val_curr = 0 # Draw
            value = val_curr
        else:
            t = board_to_tensor(sim_board)
            with torch.no_grad():
                if is_alphazero:
                    p, v = net(t)
                    value = v.item()
                    # Expansion
                    p_probs = torch.exp(p).cpu().numpy()[0]
                    for m in sim_board.legal_moves:
                        node.children[m] = MCTS_Node_Train(parent=node, prior=p_probs[encode_move(m)])
                else:
                    value = net(t).item()
                    # Expansion simple
                    for m in sim_board.legal_moves:
                        node.children[m] = MCTS_Node_Train(parent=node, prior=1.0)
        
        # 3. Backprop
        while node:
            node.visits += 1
            node.value_sum += value
            value = -value
            node = node.parent
            
    return root, legal_moves

class SimpleChessNet(nn.Module):
    def __init__(self):
        super(SimpleChessNet, self).__init__()
        self.conv1 = nn.Conv2d(12, 64, 3, padding=1) # Un peu plus large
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

# --- 4. ALGORITHMES BOOSTÉS (REWARD SHAPING) ---

def train_algo_1_vs_random_boosted(epochs=100):
    print(f"\n[Algo 1] Vs Random BOOSTED ({epochs} epochs)...")
    log_dir = f"runs/1_VsRandom_Boost_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    stats = {'loss': [], 'win_rate': [], 'material': []}
    epsilon = 0.5
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        material_diffs = []
        episode_loss = 0
        steps = 0
        agent_color = random.choice([chess.WHITE, chess.BLACK])
        
        prev_mat = get_material_score(board)

        while not board.is_game_over():
            if board.turn == agent_color:
                if random.random() < epsilon:
                    action = random.choice(list(board.legal_moves))
                else:
                    best_val = -999; action = None
                    for move in board.legal_moves:
                        board.push(move)
                        # Le réseau évalue pour le joueur qui A LE TRAIT (donc l'adversaire)
                        # On veut minimiser la valeur de l'adversaire
                        with torch.no_grad(): v = net(board_to_tensor(board)).item()
                        board.pop()
                        if -v > best_val: best_val = -v; action = move
                    if action is None: action = random.choice(list(board.legal_moves))
                
                state_tensor = board_to_tensor(board) # Avant le coup (Perspective Agent)
                board.push(action)
                
                # REWARD SHAPING
                curr_mat = get_material_score(board)
                # Gain pour l'agent ?
                diff = curr_mat - prev_mat
                mat_reward = diff if agent_color == chess.WHITE else -diff
                
                prev_mat = curr_mat

                reward = mat_reward * 0.05 # Petit bonus immédiat pour le matériel
                
                if board.is_game_over():
                    res = board.result()
                    if (res == "1-0" and agent_color == chess.WHITE) or (res == "0-1" and agent_color == chess.BLACK):
                        reward += 1
                    elif res != "1/2-1/2":
                        reward -= 1
                    target_val = reward
                else:
                    # TD: Reward + Gamma * ValeurSuivante
                    # ValeurSuivante est pour l'adversaire, donc on prend -ValeurAdverse
                    # On joue contre Random, donc difficile de prédire sa réponse, on approxime
                    with torch.no_grad():
                        next_val_opp = net(board_to_tensor(board)).item()
                    target_val = reward + 0.9 * (-next_val_opp)

                target = torch.tensor([[target_val]], device=device, dtype=torch.float32)
                loss = criterion(net(state_tensor), target)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                episode_loss += loss.item()
                steps += 1
            else:
                board.push(random.choice(list(board.legal_moves)))
                prev_mat = get_material_score(board) # Mise à jour matériel après coup adversaire
            
            material_diffs.append(get_material_score(board))

        epsilon = max(0.1, epsilon * 0.998)
        avg_loss = episode_loss / (steps + 1) if steps > 0 else 0
        res = board.result()
        is_win = 1.0 if (res == "1-0" and agent_color == chess.WHITE) or (res == "0-1" and agent_color == chess.BLACK) else 0.0
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        if agent_color == chess.BLACK: mat_adv = -mat_adv
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(is_win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Metrics/WinRate', is_win, episode)
        print_progress("Algo 1", episode, epochs, avg_loss, is_win, mat_adv, start_time)

    save_model(net, "algo1_vs_random.pth")
    writer.close()
    return stats

def train_algo_2_self_play_boosted(epochs=100):
    print(f"\n[Algo 2] Self-Play BOOSTED ({epochs} epochs)...")
    log_dir = f"runs/2_SelfPlayBoost_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    stats = {'loss': [], 'win_rate': [], 'material': []}
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        memory = []
        material_diffs = []
        prev_mat = 0
        
        while not board.is_game_over():
            moves = list(board.legal_moves)
            # Greedy avec bruit
            if random.random() < 0.2:
                best_move = random.choice(moves)
            else:
                best_val = -999; best_move = random.choice(moves)
                for move in moves:
                    board.push(move)
                    with torch.no_grad(): v = net(board_to_tensor(board)).item()
                    board.pop()
                    # Minimax: On veut minimiser la valeur pour l'adversaire
                    if -v > best_val: best_val = -v; best_move = move
            
            # Pour Algo 2 (Monte Carlo), on stocke l'état et on attend la fin
            # AJOUT: On stocke aussi le gain matériel de ce coup pour le reward shaping
            curr_mat = get_material_score(board)
            diff = curr_mat - prev_mat
            # Si c'était à Blanc de jouer, diff positif = bien.
            # Si c'était à Noir de jouer (donc get_material est positif pour l'adversaire), diff positif = mauvais pour Noir.
            # get_material retourne Blanc - Noir.
            # Si tour Blanc: on veut Maximiser (Curr - Prev)
            # Si tour Noir: on veut Minimiser (Curr - Prev) -> Maximiser (Prev - Curr)
            step_mat_gain = (curr_mat - prev_mat) if board.turn == chess.WHITE else (prev_mat - curr_mat)
            prev_mat = curr_mat

            memory.append((board_to_tensor(board), step_mat_gain))
            board.push(best_move)
            material_diffs.append(get_material_score(board))
            
        res = board.result()
        # Calcul du reward final
        final_z = 0
        if res == "1-0": final_z = 1
        elif res == "0-1": final_z = -1
        
        total_loss = 0
        # Backprop des rewards
        # Pour chaque état stocké, on calcule le reward cumulé futur
        # Attention: memory contient les états AVANT le coup.
        
        # On va traiter ça simplement : Target = FinalResult + Somme(Rewards matériels futurs)
        # Mais attention aux signes qui alternent !
        
        # Simplification SelfPlay Boosted:
        # On entraine juste sur : RewardFinal + (AdvantageMaterielFinal * 0.1)
        final_mat_score = get_material_score(board) # Blanc - Noir
        
        target_val_white = final_z + (final_mat_score * 0.05)
        # On clippe pour rester entre -1 et 1 (environ)
        target_val_white = max(-1.0, min(1.0, target_val_white))
        
        # Target actuel alterne
        target_val = target_val_white 
        
        for state, _ in memory:
            t = torch.tensor([[target_val]], device=device, dtype=torch.float32)
            loss = criterion(net(state), t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
            target_val = -target_val # Alterne pour le joueur suivant
            
        avg_loss = total_loss / len(memory)
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if res == "1-0" else 0.5 if res == "1/2-1/2" else 0.0
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Metrics/WinRate', win, episode)
        print_progress("Algo 2", episode, epochs, avg_loss, win, mat_adv, start_time)
        
    save_model(net, "algo2_selfplay_naive.pth")
    writer.close()
    return stats

def train_algo_3_dqn_boosted(epochs=100):
    print(f"\n[Algo 3] DQN BOOSTED ({epochs} epochs)...")
    log_dir = f"runs/3_DQN_Boost_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    buffer = deque(maxlen=20000) # GROS BUFFER
    batch_size = 128
    stats = {'loss': [], 'win_rate': [], 'material': []}
    epsilon = 0.5
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        episode_loss = 0
        updates = 0
        prev_mat = get_material_score(board)
        material_diffs = []
        
        while not board.is_game_over():
            state = board_to_tensor(board)
            
            if random.random() < epsilon:
                action = random.choice(list(board.legal_moves))
            else:
                best_v = -999; action = None
                for m in board.legal_moves:
                    board.push(m)
                    with torch.no_grad(): v = net(board_to_tensor(board)).item()
                    board.pop()
                    if -v > best_v: best_v = -v; action = m
                if not action: action = random.choice(list(board.legal_moves))
            
            board.push(action)
            
            # REWARD SHAPING
            curr_mat = get_material_score(board)
            if board.turn == chess.BLACK: # Blanc vient de jouer
                mat_reward = (curr_mat - prev_mat)
            else:
                mat_reward = (prev_mat - curr_mat)
            prev_mat = curr_mat
            
            step_reward = mat_reward * 0.05
            
            done = board.is_game_over()
            final_reward = 0
            if done:
                res = board.result()
                if (res == "1-0" and board.turn == chess.BLACK) or (res == "0-1" and board.turn == chess.WHITE):
                    final_reward = 1
                elif res != "1/2-1/2":
                    final_reward = -1
            
            total_reward = step_reward + final_reward

            next_state = board_to_tensor(board) if not done else None
            buffer.append((state, total_reward, next_state, done))
            material_diffs.append(curr_mat)

            if len(buffer) > 1000:
                batch = random.sample(buffer, batch_size)
                s = torch.cat([x[0] for x in batch])
                r = torch.tensor([x[1] for x in batch], device=device).unsqueeze(1)
                non_final_mask = torch.tensor([x[2] is not None for x in batch], device=device, dtype=torch.bool)
                next_vals = torch.zeros(batch_size, 1, device=device)
                if non_final_mask.sum() > 0:
                    next_s = torch.cat([x[2] for x in batch if x[2] is not None])
                    with torch.no_grad(): next_vals[non_final_mask] = net(next_s)
                
                target = r + 0.95 * (-next_vals)
                loss = criterion(net(s), target)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                episode_loss += loss.item()
                updates += 1
        
        epsilon = max(0.1, epsilon * 0.998)
        avg_loss = episode_loss / updates if updates > 0 else 0
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if (board.result()=="1-0" or board.result()=="0-1") else 0.0 # Simplifié
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        writer.add_scalar('Metrics/WinRate', win, episode)
        print_progress("Algo 3", episode, epochs, avg_loss, win, mat_adv, start_time)
        
    save_model(net, "algo3_dqn_buffer.pth")
    writer.close()
    return stats

def train_algo_4_mcts_boosted(epochs=100):
    print(f"\n[Algo 4] MCTS VALUE CORRIGÉ ({epochs} epochs)...")
    log_dir = f"runs/4_MCTS_Corrected_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    net = torch.compile(net)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    stats = {'loss': [], 'win_rate': [], 'material': []}
    
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        game_states = []
        material_diffs = []
        
        while not board.is_game_over():
            # Simulations réduites pour vitesse (ex: 25 ou 50), augmente si tu as le temps
            root, _ = run_mcts(net, board, simulations=40, is_alphazero=False)
            
            # Politique : Proportionnelle aux visites (Softmax temperature)
            if not root.children: break
            
            # Choix basé sur les visites (Plus robuste que max value)
            visits = [(m, c.visits) for m, c in root.children.items()]
            total_visits = sum(v for m, v in visits)
            probs = [v/total_visits for m, v in visits]
            moves = [m for m, v in visits]
            
            # Temperature : Exploratoire au début, Greedy à la fin
            move = np.random.choice(moves, p=probs)
            
            game_states.append(board_to_tensor(board))
            board.push(move)
            material_diffs.append(get_material_score(board))

        res = board.result()
        final_mat = get_material_score(board)
        
        # REWARD MODIFIÉ : Pénalité de temps pour éviter les nuls
        z = 0
        if res == "1-0": z = 1
        elif res == "0-1": z = -1
        
        # Material bonus
        z += final_mat * 0.05
        z = max(-1.0, min(1.0, z))
        
        ep_loss = 0
        # Backpropagation avec Gamma decay (Living penalty implicite)
        # On punit les parties longues : Reward * (0.99 ^ dist_fin)
        
        for i, state in enumerate(game_states):
            # Distance de la fin
            dist = len(game_states) - i
            # Living Penalty : -0.01 par coup
            living_penalty = -0.01 * dist
            
            target_val = z + living_penalty
            target_val = max(-1.0, min(1.0, target_val))
            
            # Inversion du target à chaque tour (Minimax)
            if i % 2 == 1: # Noir jouait
                 current_target = -target_val
            else: # Blanc jouait
                 current_target = target_val
                 
            t = torch.tensor([[current_target]], device=device, dtype=torch.float32)
            loss = criterion(net(state), t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            ep_loss += loss.item()

        avg_loss = ep_loss / len(game_states) if game_states else 0
        win = 1.0 if res == "1-0" else 0.0
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        print_progress("Algo 4", episode, epochs, avg_loss, win, mat_adv, start_time)

    save_model(net, "algo4_mcts_value.pth")
    writer.close()
    return stats

# --- ALGO 5 REVISITÉ (LE VRAI ALPHAZERO) ---

def train_algo_5_alphazero_boosted(epochs=100):
    print(f"\n[Algo 5] AlphaZero REAL MCTS ({epochs} epochs)...")
    log_dir = f"runs/5_AlphaZero_Real_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = AlphaNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    
    # Replay Buffer
    buffer = deque(maxlen=5000)
    batch_size = 512
    stats = {'loss': [], 'win_rate': [], 'material': []}
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        game_history = [] # (state, pi_target, player_turn)
        material_diffs = []
        
        while not board.is_game_over():
            # MCTS plus profond pour AlphaZero (ex: 50-100)
            # Add noise = True à la racine pour l'exploration
            root, legal_moves = run_mcts(net, board, simulations=50, is_alphazero=True, add_noise=True)
            
            if not root.children: break
            
            # Construction du Target Pi (Probabilités MCTS)
            visit_counts = np.zeros(4096)
            total_visits = sum(c.visits for c in root.children.values())
            
            # Temperature : 1 au début du jeu, 0 (greedy) après 30 coups
            temp = 1.0 if len(game_history) < 30 else 0.1
            
            moves_probs = []
            for move, child in root.children.items():
                idx = encode_move(move)
                # Formule temperature: N^(1/t)
                v = child.visits ** (1.0 / temp)
                moves_probs.append((move, v, idx))
            
            sum_v = sum(x[1] for x in moves_probs)
            probs_norm = [x[1]/sum_v for x in moves_probs]
            
            # Remplir le vecteur cible (Pi Target)
            for i, (m, v, idx) in enumerate(moves_probs):
                visit_counts[idx] = probs_norm[i]
            
            # Choisir le coup basé sur la distribution
            chosen_idx = np.random.choice(len(moves_probs), p=probs_norm)
            action = moves_probs[chosen_idx][0]
            
            game_history.append((board_to_tensor(board), visit_counts, board.turn))
            board.push(action)
            material_diffs.append(get_material_score(board))
        
        # Fin de partie : Calcul des récompenses
        res = board.result()
        final_mat = get_material_score(board)
        z_base = 0
        if res == "1-0": z_base = 1
        elif res == "0-1": z_base = -1
        
        # Ajout au buffer
        for i, (state, pi, turn) in enumerate(game_history):
            # Perspective du joueur 'turn'
            val_final = z_base if turn == chess.WHITE else -z_base
            
            # Reward Shaping léger (Matériel)
            mat_bonus = final_mat * 0.05
            if turn == chess.BLACK: mat_bonus = -mat_bonus
            
            # Living Penalty (Important pour éviter les nuls)
            steps_to_end = len(game_history) - i
            penalty = 0.005 * steps_to_end
            
            target_v = val_final + mat_bonus - penalty
            target_v = max(-1.0, min(1.0, target_v))
            
            buffer.append((state, pi, target_v))
            
        # Entrainement (Experience Replay)
        ep_loss = 0
        if len(buffer) > batch_size:
            batch = random.sample(buffer, batch_size)
            s_batch = torch.cat([b[0] for b in batch])
            pi_batch = torch.tensor(np.array([b[1] for b in batch]), device=device, dtype=torch.float32)
            v_batch = torch.tensor([b[2] for b in batch], device=device, dtype=torch.float32).unsqueeze(1)
            
            pred_log_pi, pred_v = net(s_batch)
            
            # Loss AlphaZero : (z - v)^2 - pi^T * log(p)
            loss_v = F.mse_loss(pred_v, v_batch)
            loss_pi = -torch.sum(pi_batch * pred_log_pi) / batch_size
            
            loss = loss_v + loss_pi
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            ep_loss = loss.item()
            
        win = 1.0 if res == "1-0" else 0.0
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        
        stats['loss'].append(ep_loss)
        stats['win_rate'].append(win)
        print_progress("Algo 5", episode, epochs, ep_loss, win, mat_adv, start_time)

    save_model(net, "algo5_alphazero.pth")
    writer.close()
    return stats

# --- 5. EXECUTION ---

if __name__ == "__main__":
    N_EPOCHS = 1000 # On passe aux choses sérieuses
    
    print(f"Démarrage du Benchmark BOOSTED (5 Agents) sur {device}...")
    print("Suivi : tensorboard --logdir=runs --host 0.0.0.0")
    
    results = {}
    
    try: results['1. Random'] = train_algo_1_vs_random_boosted(N_EPOCHS)
    except Exception as e: print(f"Err 1: {e}")
    
    try: results['2. SelfPlay'] = train_algo_2_self_play_boosted(N_EPOCHS)
    except Exception as e: print(f"Err 2: {e}")
    
    try: results['3. DQN'] = train_algo_3_dqn_boosted(N_EPOCHS)
    except Exception as e: print(f"Err 3: {e}")
    
    try: results['4. MCTS'] = train_algo_4_mcts_boosted(N_EPOCHS)
    except Exception as e: print(f"Err 4: {e}")
    
    try: results['5. AlphaZero'] = train_algo_5_alphazero_boosted(N_EPOCHS)
    except Exception as e: print(f"Err 5: {e}")

    print("\n✅ Terminé.")