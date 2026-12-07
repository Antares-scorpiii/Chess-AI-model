// UI Controller - wires everything together
window.addEventListener('load', async () => {
    // Load settings
    const settings = Config.load();
    console.log("Settings loaded:", settings);

    // Initialize components
    const ai = new AIEngine();
    const game = new ChessGame();
    const board = new BoardController(game, ai);

    // DOM elements
    const statusText = document.getElementById('status-text');
    const clockWhite = document.getElementById('clock-white').querySelector('.time');
    const clockBlack = document.getElementById('clock-black').querySelector('.time');
    const moveList = document.getElementById('move-list');
    const timeButtons = document.querySelectorAll('.time-button');
    const btnNewGame = document.getElementById('btn-new-game');
    const btnTakeback = document.getElementById('btn-takeback');
    const btnFlip = document.getElementById('btn-flip');
    const btnForfeit = document.getElementById('btn-forfeit');
    const showLegalMovesCheck = document.getElementById('show-legal-moves');
    const playSoundsCheck = document.getElementById('play-sounds');
    const autoQueenCheck = document.getElementById('auto-queen');
    const themeBtn = document.getElementById('theme-btn');
    const themeIcon = document.getElementById('theme-icon');

    const sunPath = '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>';
    const moonPath = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';

    function applyTheme(darkMode) {
        document.body.classList.toggle('theme-dark', darkMode);
        document.body.classList.toggle('theme-light', !darkMode);
        themeIcon.innerHTML = darkMode ? moonPath : sunPath;
    }

    // Update clock labels based on player side
    function updateClockLabels() {
        const [aiLabel, playerLabel] = document.querySelectorAll('.main-board .ruser .username'); // top, bottom
        
        const bot = ai.model ? `Aniruddh (${ai.model.name})` : 'Aniruddh';
        if (board.playerSide === 'white') {
            aiLabel.textContent = bot;
            playerLabel.textContent = 'You';
        } else {
            aiLabel.textContent = 'You';
            playerLabel.textContent = bot;
        }
    }

    // Game history tracking
    let gameHistory = [];
    const gameHistoryContainer = document.createElement('div');
    gameHistoryContainer.className = 'game-history';
    gameHistoryContainer.innerHTML = '<div class="history-header">You vs Aniruddh</div><div class="history-tally">Wins: 0 | Losses: 0 | Draws: 0</div><div class="history-list"></div>';
    
    // Insert game history above settings
    const leftPanel = document.querySelector('.left-panel');
    leftPanel.insertBefore(gameHistoryContainer, leftPanel.firstChild);

    function updateGameHistory(result, playerSide, pgn) {
        gameHistory.push({
            result: result,
            playerSide: playerSide,
            pgn: pgn,
            timestamp: new Date()
        });

        // Update tally
        const wins = gameHistory.filter(g => g.result === 'win').length;
        const losses = gameHistory.filter(g => g.result === 'loss').length;
        const draws = gameHistory.filter(g => g.result === 'draw').length;

        gameHistoryContainer.querySelector('.history-tally').textContent = `Wins: ${wins} | Losses: ${losses} | Draws: ${draws}`;

        // Add to list
        const list = gameHistoryContainer.querySelector('.history-list');
        const gameItem = document.createElement('div');
        gameItem.className = 'history-item';

        const resultText = document.createElement('span');
        resultText.textContent = `${playerSide === 'white' ? 'White' : 'Black'}: ${result === 'win' ? 'Won' : result === 'loss' ? 'Lost' : 'Draw'}`;

        const pgnLink = document.createElement('button');
        pgnLink.className = 'pgn-download-btn';
        pgnLink.textContent = 'PGN';
        pgnLink.onclick = () => {
            const blob = new Blob([pgn], { type: 'text/plain' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `game_${gameHistory.length}.pgn`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        };

        gameItem.appendChild(resultText);
        gameItem.appendChild(pgnLink);
        list.appendChild(gameItem);
        list.scrollTop = list.scrollHeight;
    }

    let gameEnded = false;

    // Apply saved settings
    game.setTimeControl(settings.timeControl);
    game.playSounds = settings.playSounds;
    board.showLegalMoves = settings.showLegalMoves;
    board.autoQueen = settings.autoQueen;
    board.setPlayerSide(settings.playerSide);
    updateClockLabels(); // Set initial clock labels

    showLegalMovesCheck.checked = settings.showLegalMoves;
    playSoundsCheck.checked = settings.playSounds;
    autoQueenCheck.checked = settings.autoQueen;
    applyTheme(settings.darkMode);

    themeBtn.addEventListener('click', () => {
        settings.darkMode = !settings.darkMode;
        applyTheme(settings.darkMode);
        Config.save(settings);
        themeBtn.classList.add('spin');
        themeBtn.addEventListener('transitionend', () => themeBtn.classList.remove('spin'), { once: true });
    });

    // ── Start screen: pick a model, download only that one, then play ──────────────
    const startScreen = document.getElementById('start');
    const playScreen = document.getElementById('play');
    const startForm = document.getElementById('start-form');
    const modelList = document.getElementById('model-list');
    const btnPlay = document.getElementById('btn-play');
    const loadBox = document.getElementById('load');
    const loadFill = document.getElementById('load-fill');
    const loadText = document.getElementById('load-text');
    const loadCancel = document.getElementById('load-cancel');
    const startError = document.getElementById('start-error');
    let models = [];
    let loading = null; // AbortController while a model downloads

    const mb = bytes => (bytes / 1e6).toFixed(1);
    const pct = x => `${(100 * x).toFixed(1)}%`;

    function renderModels() {
        modelList.querySelectorAll('.model-row').forEach(el => el.remove());
        const chosen = models.some(m => m.id === settings.modelId) ? settings.modelId : models[models.length - 1].id;
        for (const m of models) {
            const row = document.createElement('label');
            row.className = 'model-row';
            row.innerHTML = `
                <input type="radio" name="model" value="${m.id}" ${m.id === chosen ? 'checked' : ''}>
                <span class="model-name">${m.name}</span>
                <span class="model-line">${m.line}</span>
                <span class="model-details"><span class="model-details-inner">
                    <span class="model-stats">
                        <span><span class="stat-label">First choice</span><b>${pct(m.top1)}</b></span>
                        <span><span class="stat-label">In its top 5</span><b>${pct(m.top5)}</b></span>
                        <span><span class="stat-label">Download</span><b>${mb(m.bytes)} MB</b></span>
                    </span>
                    <span class="model-arch">${m.arch}</span>
                </span></span>`;
            modelList.appendChild(row);
        }
        document.getElementById('drawer-models').innerHTML = models.map(m =>
            `<li><b>${m.name}</b> <span>matches ${pct(m.top1)} · ${mb(m.bytes)} MB</span><br><span class="drawer-small">${m.line}</span></li>`
        ).join('');
    }

    function setStartState(state, message = '') {
        // state: 'idle' | 'loading' | 'error'
        btnPlay.hidden = state === 'loading';
        loadBox.hidden = state !== 'loading';
        startError.hidden = state !== 'error';
        startError.textContent = message;
        modelList.disabled = state === 'loading';
        startForm.querySelectorAll('.segmented input').forEach(i => i.disabled = state === 'loading');
    }

    function showStart() {
        playScreen.hidden = true;
        startScreen.hidden = false;
        setStartState('idle');
        btnPlay.focus();
    }

    async function startGame(event) {
        event.preventDefault();
        const form = new FormData(startForm);
        const model = models.find(m => m.id === form.get('model'));
        const time = parseInt(form.get('time'), 10);
        let side = form.get('side');
        if (side === 'random') side = Math.random() < 0.5 ? 'white' : 'black';

        loading = new AbortController();
        setStartState('loading');
        loadFill.style.width = '0%';
        loadText.textContent = `Downloading ${model.name}…`;
        try {
            await ai.load(model, (got, total) => {
                const frac = total ? Math.min(1, got / total) : 0;
                loadFill.style.width = `${(100 * frac).toFixed(1)}%`;
                loadText.textContent = `Downloading ${model.name} · ${mb(got)} / ${mb(total || got)} MB`;
            }, loading.signal);
        } catch (e) {
            loading = null;
            if (e.name === 'AbortError') { setStartState('idle'); return; }
            console.error('Model load failed:', e);
            setStartState('error', `Couldn't load ${model.name}. Check your connection and try again, or pick another model.`);
            return;
        }
        loading = null;

        settings.modelId = model.id;
        settings.timeControl = time;
        settings.playerSide = side;
        Config.save(settings);

        startScreen.hidden = true;
        playScreen.hidden = false;
        gameEnded = false;
        game.setTimeControl(time);
        game.reset();
        board.setPlayerSide(side);
        board.init(); // after the play screen is visible, so the board can size itself
        timeButtons.forEach(btn => btn.classList.toggle('active',
            parseInt(btn.dataset.time, 10) === time && btn.dataset.side === side));
        updateClockLabels();
        updateClocks();
        moveList.innerHTML = '';
        updateStatus();
        if (side === 'black') board.playAI();
    }

    startForm.addEventListener('submit', startGame);
    loadCancel.addEventListener('click', () => loading && loading.abort());

    try {
        const r = await fetch('models.json');
        models = await r.json();
        renderModels();
    } catch (e) {
        console.error('models.json failed:', e);
        setStartState('error', "Couldn't load the list of models. Reload the page to try again.");
    }
    startForm.querySelector(`input[name="time"][value="${settings.timeControl}"]`)?.click();

    // ── Menu (right-side drawer, native <dialog>: Esc and focus handling come for free) ──
    const menu = document.getElementById('menu');
    document.getElementById('menu-btn').addEventListener('click', () => menu.showModal());
    document.getElementById('menu-close').addEventListener('click', () => menu.close());
    menu.addEventListener('click', e => { if (e.target === menu) menu.close(); }); // click on the backdrop
    document.getElementById('btn-change-model').addEventListener('click', () => {
        const inGame = !playScreen.hidden && game.chess.history().length > 0 && !game.chess.game_over() && !gameEnded;
        if (inGame && !confirm('Leave this game and pick another model?')) return;
        game.stopClock();
        menu.close();
        showStart();
    });

    // Update clocks
    function updateClocks() {
        const times = game.getTimes();
        
        // Display times based on player side
        if (board.playerSide === 'white') {
            clockWhite.textContent = game.formatTime(times.white); // Player's time
            clockBlack.textContent = game.formatTime(times.black); // AI's time
        } else {
            clockWhite.textContent = game.formatTime(times.black); // Player's time  
            clockBlack.textContent = game.formatTime(times.white); // AI's time
        }

        const whiteEl = document.getElementById('clock-white');
        const blackEl = document.getElementById('clock-black');

        // Running indicators based on whose turn it is
        const isPlayerTurn = game.chess.turn() === board.playerSide[0];
        whiteEl.classList.toggle('running', game.isRunning && isPlayerTurn); // Player's clock
        blackEl.classList.toggle('running', game.isRunning && !isPlayerTurn); // AI's clock

        // Low time indicators
        if (board.playerSide === 'white') {
            whiteEl.classList.toggle('low-time', times.white < 10 && times.white > 0);
            blackEl.classList.toggle('low-time', times.black < 10 && times.black > 0);
        } else {
            whiteEl.classList.toggle('low-time', times.black < 10 && times.black > 0);
            blackEl.classList.toggle('low-time', times.white < 10 && times.white > 0);
        }
    }

    function updateStatus() {
        if (game.chess.game_over()) {
            return; // Let game over handler set the message
        }

        const currentTurn = game.chess.turn();
        const isPlayerTurn = currentTurn === board.playerSide[0];

        if (isPlayerTurn) {
            statusText.textContent = 'Your turn.';
        } else {
            statusText.textContent = 'AI is thinking...';
        }
    }

    game.onClockTick = updateClocks;

    // Update move list with full logic from guide
    function updateMoveList() {
        const history = game.chess.history({ verbose: true });
        moveList.innerHTML = '';

        for (let i = 0; i < history.length; i += 2) {
            const moveNum = Math.floor(i / 2) + 1;
            const white = history[i];
            const black = history[i + 1];

            const pair = document.createElement('div');
            pair.className = 'move-pair';

            const num = document.createElement('span');
            num.className = 'move-number';
            num.textContent = moveNum + '.';

            const whiteSpan = document.createElement('span');
            whiteSpan.className = 'move';
            whiteSpan.textContent = white.san;
            whiteSpan.onclick = () => { /* Future: Jump to position */ };

            pair.appendChild(num);
            pair.appendChild(whiteSpan);

            if (black) {
                const blackSpan = document.createElement('span');
                blackSpan.className = 'move';
                blackSpan.textContent = black.san;
                blackSpan.onclick = () => { /* Future: Jump to position */ };
                pair.appendChild(blackSpan);
            }

            moveList.appendChild(pair);
        }

        moveList.scrollTop = moveList.scrollHeight;
    }

    board.onMove = () => {
        updateMoveList();
        updateClocks();
    };

    board.onAIThinking = () => {
        statusText.textContent = 'AI is thinking...';
    };

    board.onAIDone = () => {
        updateStatus();
    };

    game.onGameOver = (message) => {
        gameEnded = true;
        // Determine winner and record result
        let result = 'draw';
        let dialogMessage = 'Draw! Play another?';

        if (message.includes('Black wins') || message.includes('White wins')) {
            const isPlayerWinner = (board.playerSide === 'white' && message.includes('White wins')) ||
                                 (board.playerSide === 'black' && message.includes('Black wins'));
            result = isPlayerWinner ? 'win' : 'loss';
            dialogMessage = isPlayerWinner ? 'You Win GG! Wish to play again?' : 'Good Game! Wish to play again?';
        }

        updateGameHistory(result, board.playerSide, game.chess.pgn());

        if (confirm(dialogMessage)) {
            const newSide = board.playerSide === 'white' ? 'black' : 'white';
            const time = settings.timeControl;

            game.setTimeControl(time);
            game.reset();
            board.setPlayerSide(newSide);
            if (board.board && typeof board.board.cancelMove === 'function') {
                board.board.cancelMove();
            }
            board.init();
            updateClockLabels();
            updateClocks();
            moveList.innerHTML = '';
            updateStatus();

            // Update active button
            timeButtons.forEach(btn => {
                if (parseInt(btn.dataset.time) === time && btn.dataset.side === newSide) {
                    btn.classList.add('active');
                } else {
                    btn.classList.remove('active');
                }
            });

            settings.playerSide = newSide;
            Config.save(settings);

            // If new side is black, AI moves first
            if (newSide === 'black' && !game.chess.game_over()) {
                board.playAI();
            }
        }
        // If user cancels, just update status
        else {
            statusText.textContent = message;
        }
    };

    // Event handlers
    btnNewGame.addEventListener('click', () => {
        // Check if game is ongoing
        if (game.chess.history().length > 0 && !game.chess.game_over() && !gameEnded) {
            if (!confirm('Game is currently ongoing. Do you want to quit this game?')) {
                return;
            }
        }

        // Randomly select one of the 6 time control options
        const timeControls = [
            { time: 180, side: 'white' }, // 3+0 White
            { time: 180, side: 'black' }, // 3+0 Black
            { time: 300, side: 'white' }, // 5+0 White
            { time: 300, side: 'black' }, // 5+0 Black
            { time: 600, side: 'white' }, // 10+0 White
            { time: 600, side: 'black' }  // 10+0 Black
        ];
        const randomIndex = Math.floor(Math.random() * timeControls.length);
        const selectedControl = timeControls[randomIndex];

        // Set the selected time control and side
        game.setTimeControl(selectedControl.time);
        board.setPlayerSide(selectedControl.side);
        updateClockLabels();

        // Update active button
        timeButtons.forEach(btn => {
            if (parseInt(btn.dataset.time) === selectedControl.time && btn.dataset.side === selectedControl.side) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        settings.timeControl = selectedControl.time;
        settings.playerSide = selectedControl.side;
        Config.save(settings);

        gameEnded = false;
        game.reset();
        board.updateBoard();
        updateClocks();
        moveList.innerHTML = '';
        updateStatus();

        // If player is black, AI moves first
        if (selectedControl.side === 'black' && !game.chess.game_over()) {
            board.playAI();
        }
    });

    btnTakeback.addEventListener('click', () => {
        if (game.undo()) {
            board.updateBoard();
            updateMoveList();
        }
    });

    btnFlip.addEventListener('click', () => {
        board.flip();
    });

    btnForfeit.addEventListener('click', () => {
        if (game.chess.history().length === 0 || game.chess.game_over() || gameEnded) return;
        game.stopClock();
        gameEnded = true;
        const winner = board.playerSide === 'white' ? 'Black' : 'White';
        game.playSound('notify');
        updateGameHistory('loss', board.playerSide, game.chess.pgn());
        statusText.textContent = `You forfeited. ${winner} wins.`;
    });

    timeButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            // Check if game is ongoing
            if (game.chess.history().length > 0 && !game.chess.game_over()) {
                if (!confirm('Game is currently ongoing. Do you want to quit this game?')) {
                    return;
                }
            }

            const time = parseInt(btn.dataset.time);
            const side = btn.dataset.side;
            timeButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            gameEnded = false;
            game.setTimeControl(time);
            game.reset();
            board.setPlayerSide(side);
            // Cancel any pending moves before reinitializing
            if (board.board && typeof board.board.cancelMove === 'function') {
                board.board.cancelMove();
            }
            board.init(); // Reinitialize board for clean state
            updateClockLabels(); // Update clock labels for new side
            updateClocks();
            moveList.innerHTML = '';
            updateStatus();

            settings.timeControl = time;
            settings.playerSide = side;
            Config.save(settings);

            // If player is black, AI moves first
            if (side === 'black' && !game.chess.game_over()) {
                board.playAI();
            }
        });
    });

    showLegalMovesCheck.addEventListener('change', (e) => {
        settings.showLegalMoves = e.target.checked;
        board.setShowLegalMoves(e.target.checked);
        Config.save(settings);
    });

    playSoundsCheck.addEventListener('change', (e) => {
        settings.playSounds = e.target.checked;
        game.playSounds = e.target.checked;
        Config.save(settings);
    });

    autoQueenCheck.addEventListener('change', (e) => {
        settings.autoQueen = e.target.checked;
        board.autoQueen = e.target.checked;
        Config.save(settings);
    });

    // Mark active time button on load
    timeButtons.forEach(btn => {
        if (parseInt(btn.dataset.time) === settings.timeControl && btn.dataset.side === settings.playerSide) {
            btn.classList.add('active');
        }
    });
});