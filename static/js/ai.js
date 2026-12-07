// ONNX Model Interface - Supports both behavioral and Maia models
 
class AIEngine {
    constructor() {
        this.session = null;
        this.isReady = false;
        this.model = null;          // entry from models.json
        this.encoding = null;
        this.maiaPolicyIndex = null;
    }

    // Download the chosen model (with progress) and create the ONNX session. Only this model is fetched.
    async load(model, onProgress = () => {}, signal) {
        this.isReady = false;
        this.model = model;
        this.encoding = model.encoding;
        if ((this.encoding === 'maia_policy_1858' || this.encoding === 'maia_lc0_112') && !this.maiaPolicyIndex) {
            const r = await fetch('maia_model/maia_policy_index.json', { signal });
            if (!r.ok) throw new Error(`policy index: HTTP ${r.status}`);
            this.maiaPolicyIndex = await r.json();
        }
        const bytes = await AIEngine.fetchWithProgress(model.file, model.bytes, onProgress, signal);
        if (this.encoding === 'maia3_4352') {
            if (this.worker) this.worker.terminate();
            this.worker = new Worker('js/maia3-worker.js');
            this.pending = new Map();
            this.nextId = 0;
            await new Promise((resolve, reject) => {
                this.worker.onmessage = ({ data }) => {
                    if (data.type === 'loaded') resolve();
                    else if (data.type === 'error' && data.id === undefined) reject(new Error(data.message));
                    else if (this.pending.has(data.id)) {
                        const { resolve: ok, reject: fail } = this.pending.get(data.id);
                        this.pending.delete(data.id);
                        data.type === 'error' ? fail(new Error(data.message)) : ok(data.logits);
                    }
                };
                this.worker.postMessage({ type: 'load', bytes }, [bytes.buffer]);
            });
        } else {
            this.session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
        }
        this.isReady = true;
    }

    static async fetchWithProgress(url, expectedBytes, onProgress, signal) {
        const response = await fetch(url, { signal });
        if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
        const total = Number(response.headers.get('content-length')) || expectedBytes || 0;
        if (!response.body) {
            const buf = new Uint8Array(await response.arrayBuffer());
            onProgress(buf.length, total || buf.length);
            return buf;
        }
        const reader = response.body.getReader();
        const chunks = [];
        let received = 0;
        for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            received += value.length;
            onProgress(received, total);
        }
        const out = new Uint8Array(received);
        let offset = 0;
        for (const c of chunks) { out.set(c, offset); offset += c.length; }
        return out;
    }

    boardToTensor(chess, clockRatio = 1.0) {
        if (this.encoding === 'maia_lc0_112') return AIEngine.maiaLc0Board(chess);
        if (this.encoding === 'maia_policy_1858') return this._maiaBoard(chess);
        return this._behavioralBoard(chess, clockRatio);
    }

    // Lc0 classical 112-plane input, matching board_to_maia_tensor() in src/core/data/features.py:
    // planes 13*h .. 13*h+12 for the position h plies ago (own pieces, opponent pieces, "seen before"),
    // all from the perspective of the side to move now; 104-107 castling (us O-O-O, us O-O, them O-O-O, them O-O),
    // 108 black to move, 109 halfmove clock (raw), 111 ones. The site's games always start from the initial position.
    static maiaLc0Board(chess) {
        const tensor = new Float32Array(112 * 64);
        const turn = chess.turn();
        const flip = turn === 'b';

        // Replay the game to recover every position and its repetition key
        const replay = new Chess();
        const boards = [replay.board()];
        const keys = [AIEngine.repetitionKey(replay)];
        for (const mv of chess.history({ verbose: true })) {
            replay.move({ from: mv.from, to: mv.to, promotion: mv.promotion });
            boards.push(replay.board());
            keys.push(AIEngine.repetitionKey(replay));
        }

        const typeIdx = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
        for (let h = 0; h < 8; h++) {
            const i = boards.length - 1 - h;
            if (i < 0) break;
            const base = 13 * h;
            const board = boards[i];
            for (let r = 0; r < 8; r++) {
                for (let c = 0; c < 8; c++) {
                    const piece = board[r][c];
                    if (!piece) continue;
                    const plane = base + (piece.color === turn ? 0 : 6) + typeIdx[piece.type];
                    const rank = flip ? r : 7 - r; // board.mirror() for black flips ranks only
                    tensor[plane * 64 + rank * 8 + c] = 1.0;
                }
            }
            if (keys.indexOf(keys[i]) < i) tensor.fill(1.0, (base + 12) * 64, (base + 13) * 64);
        }

        const fields = chess.fen().split(' ');
        const castling = fields[2];
        const [usK, usQ, themK, themQ] = flip ? ['k', 'q', 'K', 'Q'] : ['K', 'Q', 'k', 'q'];
        if (castling.includes(usQ)) tensor.fill(1.0, 104 * 64, 105 * 64);
        if (castling.includes(usK)) tensor.fill(1.0, 105 * 64, 106 * 64);
        if (castling.includes(themQ)) tensor.fill(1.0, 106 * 64, 107 * 64);
        if (castling.includes(themK)) tensor.fill(1.0, 107 * 64, 108 * 64);
        if (flip) tensor.fill(1.0, 108 * 64, 109 * 64);
        tensor.fill(parseInt(fields[4], 10), 109 * 64, 110 * 64);
        tensor.fill(1.0, 111 * 64, 112 * 64);
        return tensor;
    }

    // Same notion of "same position" as python-chess's transposition key: placement, side to move, castling,
    // and the en-passant square only when an en-passant capture is actually legal.
    static repetitionKey(chess) {
        const [placement, turn, castling, ep] = chess.fen().split(' ');
        const epLegal = ep !== '-' && chess.moves({ verbose: true }).some(m => m.flags.includes('e'));
        return `${placement} ${turn} ${castling} ${epLegal ? ep : '-'}`;
    }

    _behavioralBoard(chess, clockRatio = 1.0) {
        // Matches board_to_tensor() in src/core/data/features.py
        const tensor = new Float32Array(19 * 8 * 8);
        const board = chess.board();
        const PLANES = { P:0, N:1, B:2, R:3, Q:4, K:5, p:6, n:7, b:8, r:9, q:10, k:11 };

        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const piece = board[row][col];
                if (!piece) continue;
                const key = piece.color === 'w' ? piece.type.toUpperCase() : piece.type;
                tensor[PLANES[key] * 64 + (7 - row) * 8 + col] = 1.0;
            }
        }

        const parts = chess.fen().split(' ');
        const castling = parts[2];
        if (castling.includes('K')) tensor.fill(1.0, 12 * 64, 13 * 64);
        if (castling.includes('Q')) tensor.fill(1.0, 13 * 64, 14 * 64);
        if (castling.includes('k')) tensor.fill(1.0, 14 * 64, 15 * 64);
        if (castling.includes('q')) tensor.fill(1.0, 15 * 64, 16 * 64);
        tensor.fill(chess.turn() === 'w' ? 1.0 : 0.0, 16 * 64, 17 * 64);
        tensor.fill(parseInt(parts[4]) / 100, 17 * 64, 18 * 64);
        tensor.fill(Math.min(1.0, clockRatio), 18 * 64, 19 * 64);  // clock ratio, as in parse.py
        return tensor;
    }

    _maiaBoard(chess) {
        // Matches board_to_maia_tensor() in src/core/data/features.py exactly.
        // Python uses board.mirror() for black: rank-flip (same file) + color swap.
        // For black: chess.js (row, col) → python tensor index (row, col) — no file flip.
        // For white: chess.js row 0=rank8 → python rank 7, so sqIdx = (7-row)*8 + col.
        const tensor = new Float32Array(112 * 8 * 8);
        const isBlack = chess.turn() === 'b';
        const board = chess.board();
        const typeMap = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };

        for (let row = 0; row < 8; row++) {
            for (let col = 0; col < 8; col++) {
                const piece = board[row][col];
                if (!piece) continue;
                const isOwn = piece.color === chess.turn();
                const plane = (isOwn ? 0 : 6) + typeMap[piece.type];
                const sqIdx = isBlack ? row * 8 + col : (7 - row) * 8 + col;
                tensor[plane * 64 + sqIdx] = 1.0;
            }
        }

        // Plane 12: always 1.0 (Lc0 constant)
        tensor.fill(1.0, 12 * 64, 13 * 64);

        const parts = chess.fen().split(' ');
        const castling = parts[2];

        // Planes 104-107: castling — own KS, own QS, opp KS, opp QS
        const [ownK, ownQ, oppK, oppQ] = isBlack ? ['k', 'q', 'K', 'Q'] : ['K', 'Q', 'k', 'q'];
        if (castling.includes(ownK)) tensor.fill(1.0, 104 * 64, 105 * 64);
        if (castling.includes(ownQ)) tensor.fill(1.0, 105 * 64, 106 * 64);
        if (castling.includes(oppK)) tensor.fill(1.0, 106 * 64, 107 * 64);
        if (castling.includes(oppQ)) tensor.fill(1.0, 107 * 64, 108 * 64);

        // Plane 108: always 1.0 (side-to-move, always current player's view)
        tensor.fill(1.0, 108 * 64, 109 * 64);

        // Plane 109: 50-move rule
        tensor.fill(parseInt(parts[4]) / 100, 109 * 64, 110 * 64);

        // Plane 111: always 1.0
        tensor.fill(1.0, 111 * 64, 112 * 64);

        return tensor;
    }
 
    moveToIndex64x64(from, to) {
        const files = 'abcdefgh';
        const fromIdx = files.indexOf(from[0]) + (parseInt(from[1]) - 1) * 8;
        const toIdx = files.indexOf(to[0]) + (parseInt(to[1]) - 1) * 8;
        return fromIdx * 64 + toIdx;
    }
 
    moveToUCI(move) {
        // Convert chess.js move to UCI string
        let uci = move.from + move.to;
        if (move.promotion) {
            uci += move.promotion;
        }
        return uci;
    }
 
    getMaiaMoveIndex(move, isBlack) {
        // Matches move_to_maia_index() in src/core/data/features.py.
        // For black, mirror ranks (chess.square_mirror flips rank, same file): rank r → (9-r).
        let from = move.from, to = move.to;
        if (isBlack) {
            const mir = sq => sq[0] + String(9 - parseInt(sq[1]));
            from = mir(move.from);
            to = mir(move.to);
        }
        let uci = from + to + (move.promotion || '');
        if (uci.endsWith('n')) uci = uci.slice(0, -1); // Lc0 drops knight promotion suffix

        if (this.maiaPolicyIndex && this.maiaPolicyIndex[uci] !== undefined) {
            return this.maiaPolicyIndex[uci];
        }
        console.warn('Move not in Maia policy index:', uci);
        return -1;
    }
 
    async predict(chess, clockRatio = 1.0) {
        if (!this.isReady) return null;
        if (this.encoding === 'maia3_4352') return this.predictMaia3(chess);
 
        const inputData = this.boardToTensor(chess, clockRatio);
        const isMaia = this.encoding === 'maia_policy_1858' || this.encoding === 'maia_lc0_112';
        const shape = isMaia ? [1, 112, 8, 8] : [1, 19, 8, 8];
        const inputTensor = new ort.Tensor('float32', inputData, shape);

        const results = await this.session.run({ board: inputTensor });
        const logits = results.policy_logits.data;

        const legalMoves = chess.moves({ verbose: true });
        if (legalMoves.length === 0) return null;

        let bestMove = null;
        let bestScore = -Infinity;

        if (!isMaia) {
            for (const move of legalMoves) {
                const idx = this.moveToIndex64x64(move.from, move.to);
                if (idx < logits.length && logits[idx] > bestScore) {
                    bestScore = logits[idx];
                    bestMove = move;
                }
            }
        } else {
            const isBlack = chess.turn() === 'b';
            for (const move of legalMoves) {
                const idx = this.getMaiaMoveIndex(move, isBlack);
                if (idx >= 0 && idx < logits.length && logits[idx] > bestScore) {
                    bestScore = logits[idx];
                    bestMove = move;
                }
            }
        }
 
        return bestMove;
    }

    // ── maia3 ─────────────────────────────────────────────────────────────────────
    // Matches CSSLab's maia3 tokenize_board + get_historical_tokens (src/maia3/common.py):
    // each square is a token with 12 one-hot piece planes for each of the last 8 positions, oldest first; every
    // position is mirrored when black is to move in it; early in the game the first position fills the gap.
    static maia3Tokens(chess) {
        const typeIdx = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
        const encode = (game) => {
            const t = new Float32Array(64 * 12);
            const turn = game.turn();
            const board = game.board();
            for (let r = 0; r < 8; r++) {
                for (let c = 0; c < 8; c++) {
                    const piece = board[r][c];
                    if (!piece) continue;
                    const rank = turn === 'b' ? r : 7 - r;
                    t[(rank * 8 + c) * 12 + (piece.color === turn ? 0 : 6) + typeIdx[piece.type]] = 1.0;
                }
            }
            return t;
        };
        const replay = new Chess();
        const positions = [encode(replay)];
        for (const mv of chess.history({ verbose: true })) {
            replay.move({ from: mv.from, to: mv.to, promotion: mv.promotion });
            positions.push(encode(replay));
        }
        let last8 = positions.slice(-8);
        while (last8.length < 8) last8 = [last8[0], ...last8];
        const tokens = new Float32Array(64 * 96);
        for (let sq = 0; sq < 64; sq++) {
            for (let k = 0; k < 8; k++) {
                for (let f = 0; f < 12; f++) tokens[sq * 96 + k * 12 + f] = last8[k][sq * 12 + f];
            }
        }
        return tokens;
    }

    // Index into maia3's 4,352-move list, from the side to move's perspective.
    static maia3MoveIndex(move, turn) {
        const sq = (name) => {
            const file = name.charCodeAt(0) - 97;
            let rank = parseInt(name[1], 10) - 1;
            if (turn === 'b') rank = 7 - rank;
            return { file, rank, index: rank * 8 + file };
        };
        const from = sq(move.from), to = sq(move.to);
        if (move.promotion) {
            const piece = { q: 0, r: 1, b: 2, n: 3 }[move.promotion];
            return 4096 + (from.file * 8 + to.file) * 4 + piece;
        }
        return from.index * 64 + to.index;
    }

    async predictMaia3(chess) {
        const legal = chess.moves({ verbose: true });
        if (legal.length === 0) return null;
        const id = this.nextId++;
        const logits = await new Promise((resolve, reject) => {
            this.pending.set(id, { resolve, reject });
            // The bot plays as me: my typical rating as "self"; the visitor's rating is unknown, so the same.
            this.worker.postMessage({ type: 'predict', id, tokens: AIEngine.maia3Tokens(chess),
                                      selfElo: this.model.elo, oppoElo: this.model.elo });
        });
        const turn = chess.turn();
        let best = null, bestScore = -Infinity;
        for (const mv of legal) {
            const score = logits[AIEngine.maia3MoveIndex(mv, turn)];
            if (score > bestScore) { bestScore = score; best = mv; }
        }
        return best;
    }
}
