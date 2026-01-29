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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Création du dossier de sauvegarde
if not os.path.exists("saved_models"):
    os.makedirs("saved_models")


def save_model(net, filename):
    """Sauvegarde les poids du modèle."""
    path = f"saved_models/{filename}"
    torch.save(net.state_dict(), path)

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

#Modeles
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


def train_algo_vs_random(epochs=100):
    print(f"\n[Algo 1] Vs Random ({epochs} epochs)...")
    log_dir = f"runs/1_VsRandom_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    stats = {'loss': [], 'win_rate': [], 'material': []}
    epsilon = 0.3
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        material_diffs = []
        episode_loss = 0
        steps = 0
        agent_color = random.choice([chess.WHITE, chess.BLACK])
        
        while not board.is_game_over():
            if board.turn == agent_color:
                if random.random() < epsilon:
                    action = random.choice(list(board.legal_moves))
                else:
                    best_val = -999; action = None
                    for move in board.legal_moves:
                        board.push(move)
                        t = board_to_tensor(board)
                        with torch.no_grad(): v = net(t).item()
                        board.pop()
                        if v > best_val: best_val = v; action = move
                    if action is None: action = random.choice(list(board.legal_moves))
                state_tensor = board_to_tensor(board)
                board.push(action)
                
                reward = 0
                if board.is_game_over():
                    res = board.result()
                    if res == "1-0" and agent_color == chess.WHITE: reward = 1
                    elif res == "0-1" and agent_color == chess.BLACK: reward = 1
                    elif res == "1/2-1/2": reward = 0
                    else: reward = -1
                
                target = torch.tensor([[reward]], device=device, dtype=torch.float32)
                loss = criterion(net(state_tensor), target)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                episode_loss += loss.item()
                steps += 1
            else:
                board.push(random.choice(list(board.legal_moves)))
            
            material_diffs.append(get_material_score(board))

        epsilon = max(0.05, epsilon * 0.99)
        avg_loss = episode_loss / (steps + 1) if steps > 0 else 0
        res = board.result()
        is_win = 1.0 if (res == "1-0" and agent_color == chess.WHITE) or (res == "0-1" and agent_color == chess.BLACK) else 0.5 if res == "1/2-1/2" else 0.0
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        if agent_color == chess.BLACK: mat_adv = -mat_adv
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(is_win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Training/Loss', avg_loss, episode)
        writer.add_scalar('Metrics/WinRate', is_win, episode)
        
        print_progress("Algo 1", episode, epochs, avg_loss, is_win, mat_adv, start_time)

    save_model(net, "algo1_vs_random.pth")
    writer.close()
    return stats

def train_algo_self_play_naive(epochs=100):
    print(f"\n[Algo 2] Self-Play Naïf ({epochs} epochs)...")
    log_dir = f"runs/2_SelfPlayNaive_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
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
        while not board.is_game_over():
            moves = list(board.legal_moves)
            best_val = -999; best_move = random.choice(moves)
            if random.random() > 0.1:
                for move in moves:
                    board.push(move)
                    with torch.no_grad(): v = net(board_to_tensor(board)).item()
                    board.pop()
                    if v > best_val: best_val = v; best_move = move
            memory.append(board_to_tensor(board))
            board.push(best_move)
            material_diffs.append(get_material_score(board))
            
        res = board.result()
        total_loss = 0
        z = 1 if res == "1-0" else -1 if res == "0-1" else 0
        target_val = z 
        for state in memory:
            t = torch.tensor([[target_val]], device=device, dtype=torch.float32)
            loss = criterion(net(state), t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
            target_val = -target_val
            
        avg_loss = total_loss / len(memory)
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if res == "1-0" else 0.5 if res == "1/2-1/2" else 0.0
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Training/Loss', avg_loss, episode)
        writer.add_scalar('Metrics/WinRate', win, episode)
        print_progress("Algo 2", episode, epochs, avg_loss, win, mat_adv, start_time)
        
    save_model(net, "algo2_selfplay_naive.pth")
    writer.close()
    return stats

def train_algo_replay_buffer(epochs=100):
    print(f"\n[Algo 3] DQN + Buffer ({epochs} epochs)...")
    log_dir = f"runs/3_DQN_Buffer_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    buffer = deque(maxlen=5000)
    batch_size = 64
    stats = {'loss': [], 'win_rate': [], 'material': []}
    epsilon = 0.5
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        material_diffs = []
        episode_loss = 0
        updates = 0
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
                    if v > best_v: best_v = v; action = m
                if not action: action = random.choice(list(board.legal_moves))
            
            board.push(action)
            material_diffs.append(get_material_score(board))
            done = board.is_game_over()
            reward = 0
            if done:
                res = board.result()
                if res == "1-0" and board.turn == chess.BLACK: reward = 1
                elif res == "0-1" and board.turn == chess.WHITE: reward = 1
                elif res == "1/2-1/2": reward = 0
                else: reward = -1
            
            next_state = board_to_tensor(board) if not done else None
            buffer.append((state, reward, next_state, done))
            
            if len(buffer) > batch_size:
                batch = random.sample(buffer, batch_size)
                s = torch.cat([x[0] for x in batch])
                r = torch.tensor([x[1] for x in batch], device=device).unsqueeze(1)
                non_final_mask = torch.tensor([x[2] is not None for x in batch], device=device, dtype=torch.bool)
                next_vals = torch.zeros(batch_size, 1, device=device)
                if non_final_mask.sum() > 0:
                    next_s = torch.cat([x[2] for x in batch if x[2] is not None])
                    with torch.no_grad(): next_vals[non_final_mask] = net(next_s)
                
                target = r - 0.95 * next_vals
                loss = criterion(net(s), target)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                episode_loss += loss.item()
                updates += 1
        
        epsilon = max(0.1, epsilon * 0.995)
        avg_loss = episode_loss / updates if updates > 0 else 0
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if board.result() == "1-0" else 0.5 if board.result() == "1/2-1/2" else 0.0
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Training/Loss', avg_loss, episode)
        writer.add_scalar('Metrics/WinRate', win, episode)
        print_progress("Algo 3", episode, epochs, avg_loss, win, mat_adv, start_time)
        
    save_model(net, "algo3_dqn_buffer.pth")
    writer.close()
    return stats

def train_algo_mcts_value(epochs=100):
    print(f"\n[Algo 4] MCTS + Value Net ({epochs} epochs)...")
    log_dir = f"runs/4_MCTS_Value_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    stats = {'loss': [], 'win_rate': [], 'material': []}

    class Node:
        def __init__(self, board, parent=None, move=None):
            self.board = board; self.parent = parent; self.move = move
            self.children = []; self.visits = 0; self.value = 0
            self.untried = list(board.legal_moves)
    
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        material_diffs = []
        game_states = [] 
        while not board.is_game_over():
            root = Node(board.copy())
            for _ in range(10): 
                node = root; temp_b = board.copy()
                while not node.untried and node.children:
                    node = max(node.children, key=lambda c: c.value/(c.visits+1e-5) + math.sqrt(2*math.log(root.visits+1)/(c.visits+1e-5)))
                    temp_b.push(node.move)
                if node.untried:
                    m = node.untried.pop(); temp_b.push(m)
                    node = Node(temp_b, parent=node, move=m); node.parent.children.append(node)
                val = 0
                if temp_b.is_game_over():
                    res = temp_b.result()
                    val = 1 if (res=="1-0" and temp_b.turn==chess.BLACK) or (res=="0-1" and temp_b.turn==chess.WHITE) else -1
                else:
                    with torch.no_grad(): val = net(board_to_tensor(temp_b)).item()
                while node: node.visits += 1; node.value += val; node = node.parent; val = -val
            
            if root.children: move = max(root.children, key=lambda c: c.visits).move
            else: move = random.choice(list(board.legal_moves))
            
            game_states.append(board_to_tensor(board))
            board.push(move)
            material_diffs.append(get_material_score(board))

        res = board.result()
        z = 1 if res == "1-0" else -1 if res == "0-1" else 0
        ep_loss = 0
        target_val = z
        for state in game_states:
            t = torch.tensor([[target_val]], device=device, dtype=torch.float32)
            loss = criterion(net(state), t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            ep_loss += loss.item()
            target_val = -target_val
            
        avg_loss = ep_loss / len(game_states)
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if res == "1-0" else 0.5 if res == "1/2-1/2" else 0.0
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Training/Loss', avg_loss, episode)
        print_progress("Algo 4", episode, epochs, avg_loss, win, mat_adv, start_time)

    # SAUVEGARDE
    save_model(net, "algo4_mcts_value.pth")
    writer.close()
    return stats

def train_algo_mcts_high_explore(epochs=100):
    print(f"\n[Algo 4+] MCTS High Explore ({epochs} epochs)...")
    log_dir = f"runs/4_MCTS_HighExp_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = SimpleChessNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    stats = {'loss': [], 'win_rate': [], 'material': []}

    class Node:
        def __init__(self, board, parent=None, move=None):
            self.board = board; self.parent = parent; self.move = move
            self.children = []; self.visits = 0; self.value = 0
            self.untried = list(board.legal_moves)

    start_time = time.time()
    exploration_constant = 3.0

    for episode in range(epochs):
        board = chess.Board()
        material_diffs = []
        game_states = [] 
        while not board.is_game_over():
            root = Node(board.copy())
            for _ in range(10): 
                node = root; temp_b = board.copy()
                while not node.untried and node.children:
                    node = max(node.children, key=lambda c: (c.value / (c.visits + 1e-5)) + exploration_constant * math.sqrt(math.log(root.visits + 1) / (c.visits + 1e-5)))
                    temp_b.push(node.move)
                if node.untried:
                    m = node.untried.pop(); temp_b.push(m)
                    node = Node(temp_b, parent=node, move=m); node.parent.children.append(node)
                val = 0
                if temp_b.is_game_over():
                    res = temp_b.result()
                    val = 1 if (res=="1-0" and temp_b.turn==chess.BLACK) or (res=="0-1" and temp_b.turn==chess.WHITE) else -1
                else:
                    with torch.no_grad(): val = net(board_to_tensor(temp_b)).item()
                while node: node.visits += 1; node.value += val; node = node.parent; val = -val
            
            if root.children:
                visits = np.array([c.visits for c in root.children])
                probs = visits / visits.sum()
                choice = np.random.choice(len(root.children), p=probs)
                move = root.children[choice].move
            else: move = random.choice(list(board.legal_moves))
            
            game_states.append(board_to_tensor(board))
            board.push(move)
            material_diffs.append(get_material_score(board))

        res = board.result()
        z = 1 if res == "1-0" else -1 if res == "0-1" else 0
        ep_loss = 0
        target_val = z
        for state in game_states:
            t = torch.tensor([[target_val]], device=device, dtype=torch.float32)
            loss = criterion(net(state), t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            ep_loss += loss.item()
            target_val = -target_val
            
        avg_loss = ep_loss / len(game_states)
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if res == "1-0" else 0.5 if res == "1/2-1/2" else 0.0
        
        stats['loss'].append(avg_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Training/Loss', avg_loss, episode)
        print_progress("Algo 4+", episode, epochs, avg_loss, win, mat_adv, start_time)

    # SAUVEGARDE
    save_model(net, "algo4_mcts_high_explore.pth")
    writer.close()
    return stats

def train_algo_alphazero(epochs=100):
    print(f"\n[Algo 5] AlphaZero ({epochs} epochs)...")
    log_dir = f"runs/5_AlphaZero_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = AlphaNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    buffer = deque(maxlen=2000)
    stats = {'loss': [], 'win_rate': [], 'material': []}
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        game_history = []
        material_diffs = []
        step_count = 0
        while not board.is_game_over():
            temp = 1.0 if step_count < 10 else 0.5
            probs, val_est = get_valid_policy(net, board, temp=temp)
            action_code = np.random.choice(4096, p=probs)
            move = decode_move(action_code, board)
            
            game_history.append((board_to_tensor(board), probs, board.turn))
            board.push(move)
            material_diffs.append(get_material_score(board))
            step_count += 1
        
        res = board.result()
        z_final = 1 if res == "1-0" else -1 if res == "0-1" else 0
        for state, pi_prob, turn in game_history:
            target_val = z_final if turn == chess.WHITE else -z_final
            buffer.append((state, pi_prob, target_val))
        
        ep_loss = 0
        if len(buffer) > 64:
            batch = random.sample(buffer, 64)
            s = torch.cat([b[0] for b in batch])
            target_p = torch.tensor(np.array([b[1] for b in batch]), device=device, dtype=torch.float32)
            target_v = torch.tensor([b[2] for b in batch], device=device, dtype=torch.float32).unsqueeze(1)
            pred_log_p, pred_v = net(s)
            loss_v = F.mse_loss(pred_v, target_v)
            loss_p = -torch.sum(target_p * pred_log_p) / 64
            pred_p = torch.exp(pred_log_p)
            entropy = -torch.sum(pred_p * pred_log_p) / 64
            loss = loss_v + loss_p - (0.01 * entropy)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            ep_loss = loss.item()
            writer.add_scalar('Loss/Total', ep_loss, episode)
            
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if res == "1-0" else 0.5 if res == "1/2-1/2" else 0.0
        stats['loss'].append(ep_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Metrics/WinRate', win, episode)
        print_progress("Algo 5", episode, epochs, ep_loss, win, mat_adv, start_time)

    # SAUVEGARDE
    save_model(net, "algo5_alphazero.pth")
    writer.close()
    return stats

def train_algo_alphazero_high_explore(epochs=100):
    print(f"\n[Algo 5+] AlphaZero High Explore ({epochs} epochs)...")
    log_dir = f"runs/5_AlphaZero_HighExp_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    net = AlphaNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    buffer = deque(maxlen=2000)
    stats = {'loss': [], 'win_rate': [], 'material': []}
    start_time = time.time()

    for episode in range(epochs):
        board = chess.Board()
        game_history = []
        material_diffs = []
        step_count = 0
        
        while not board.is_game_over():
            temp = 2.0 if step_count < 30 else 1.0
            probs, val_est = get_valid_policy(net, board, temp=temp)
            legal_moves = list(board.legal_moves)
            if not legal_moves: break
            legal_indices = [encode_move(m) for m in legal_moves]
            noise = np.random.dirichlet([0.3] * len(legal_indices))
            probs[legal_indices] = 0.75 * probs[legal_indices] + 0.25 * noise
            current_sum = probs.sum()
            if current_sum > 0: probs = probs / current_sum
            else: probs[legal_indices] = 1.0 / len(legal_indices)

            action_code = np.random.choice(4096, p=probs)
            move = decode_move(action_code, board)
            if move not in board.legal_moves: move = random.choice(legal_moves)

            game_history.append((board_to_tensor(board), probs, board.turn))
            board.push(move)
            material_diffs.append(get_material_score(board))
            step_count += 1
        
        res = board.result()
        z_final = 1 if res == "1-0" else -1 if res == "0-1" else 0
        for state, pi_prob, turn in game_history:
            target_val = z_final if turn == chess.WHITE else -z_final
            buffer.append((state, pi_prob, target_val))
        
        ep_loss = 0
        if len(buffer) > 64:
            batch = random.sample(buffer, 64)
            s = torch.cat([b[0] for b in batch])
            target_p = torch.tensor(np.array([b[1] for b in batch]), device=device, dtype=torch.float32)
            target_v = torch.tensor([b[2] for b in batch], device=device, dtype=torch.float32).unsqueeze(1)
            pred_log_p, pred_v = net(s)
            loss_v = F.mse_loss(pred_v, target_v)
            loss_p = -torch.sum(target_p * pred_log_p) / 64
            pred_p = torch.exp(pred_log_p)
            entropy = -torch.sum(pred_p * pred_log_p) / 64
            loss = loss_v + loss_p - (0.01 * entropy)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            ep_loss = loss.item()
            writer.add_scalar('Loss/Total', ep_loss, episode)
            
        mat_adv = np.mean(material_diffs) if material_diffs else 0
        win = 1.0 if res == "1-0" else 0.5 if res == "1/2-1/2" else 0.0
        stats['loss'].append(ep_loss)
        stats['win_rate'].append(win)
        stats['material'].append(mat_adv)
        writer.add_scalar('Metrics/WinRate', win, episode)
        print_progress("Algo 5+", episode, epochs, ep_loss, win, mat_adv, start_time)

    # SAUVEGARDE
    save_model(net, "algo5_alphazero_high_explore.pth")
    writer.close()
    return stats

# --- 6. EXECUTION ---

if __name__ == "__main__":
    N_EPOCHS = 1000
    
    print(f"Démarrage du Benchmark (7 Agents) sur {device}...")
    print("Suivi : tensorboard --logdir=runs --host 0.0.0.0")
    
    results = {}
    try: results['1. Random'] = train_algo_vs_random(N_EPOCHS)
    except Exception as e: print(f"Err 1: {e}")
    try: results['2. SelfPlay'] = train_algo_self_play_naive(N_EPOCHS)
    except Exception as e: print(f"Err 2: {e}")
    try: results['3. DQN'] = train_algo_replay_buffer(N_EPOCHS)
    except Exception as e: print(f"Err 3: {e}")
    try: results['4. MCTS'] = train_algo_mcts_value(N_EPOCHS)
    except Exception as e: print(f"Err 4: {e}")
    try: results['5. MCTS High'] = train_algo_mcts_high_explore(N_EPOCHS)
    except Exception as e: print(f"Err 4+: {e}")
    try: results['6. AlphaZero'] = train_algo_alphazero(N_EPOCHS)
    except Exception as e: print(f"Err 5: {e}")
    try: results['7. AlphaZero High'] = train_algo_alphazero_high_explore(N_EPOCHS)
    except Exception as e: print(f"Err 5+: {e}")

    print("\n✅ Terminé. Génération du graphique final...")
    
    def smooth(data, w=5):
        if len(data) < w: return data
        return np.convolve(data, np.ones(w)/w, mode='valid')

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 20))
    colors = ['gray', 'purple', 'blue', 'orange', 'red', 'green', 'lime']
    
    for (name, data), color in zip(results.items(), colors):
        if not data or not data.get('loss'): continue
        ax1.plot(smooth(data['loss'], 5), label=name, color=color)
        if len(data['win_rate']) > 10:
            ax2.plot(smooth(data['win_rate'], 10), label=name, color=color)
        else:
            ax2.plot(data['win_rate'], label=name, color=color)
        ax3.plot(smooth(data['material'], 5), label=name, color=color)

    ax1.set_title("Loss (Erreur)"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.set_title("Win Rate (Lissé)"); ax2.grid(True, alpha=0.3)
    ax3.set_title("Avantage Matériel"); ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("benchmark_final_complete.png")
    print(f"Graphique sauvegardé : benchmark_final_complete.png")