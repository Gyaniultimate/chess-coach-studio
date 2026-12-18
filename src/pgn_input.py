"""Strict single game parsing and annotated mainline/branch extraction."""
import io,re,chess,chess.pgn
def parse(text):
    text=text.strip().lstrip('\ufeff')
    if not text:raise ValueError("PGN text is empty.")
    source=io.StringIO(text)
    game=chess.pgn.read_game(source)
    if game is None:raise ValueError('No PGN game found')
    if game.errors:raise ValueError('Invalid PGN: '+str(game.errors[0]))
    if chess.pgn.read_game(source) is not None:raise ValueError('Select one game per review.')
    if not game.board().is_valid() or type(game.board()) is not chess.Board or game.board().chess960:
        raise ValueError('Expected a valid standard chess position')
    # python-chess silently skips unrecognized movetext. Inspect the gaps too.
    clean=re.sub(r'(?m)^\s*\[[^\n]*\]\s*$|^%[^\n]*|;[^\n]*|\{[^}]*\}', ' ',text)
    tokens=chess.pgn.MOVETEXT_REGEX
    rest=tokens.sub(' ',clean)
    if re.sub(r'\d+\.+|[.\s+#]+','',rest):raise ValueError('Unrecognized PGN text: '+rest.strip()[:70])
    level=0
    ended=False
    for match in tokens.finditer(clean):
        t=match.group().strip()
        if ended:raise ValueError('Unexpected moves after game result')
        if t=='(':level+=1
        if t==')':level-=1
        if level<0:raise ValueError('Unbalanced PGN variation')
        if level==0 and t in ('*','1-0','0-1','1/2-1/2'):ended=True
    if level:raise ValueError('Unclosed PGN variation')
    if not game.variations:raise ValueError('PGN contains no moves.')
    if len(list(game.mainline_moves()))>300:raise ValueError('PGN exceeds 300 plies limit')
    annotated(game)
    return game

def annotated(game):
    def visit(node,b,prefix):
        for idx,child in enumerate(node.variations):
            if child.move not in b.legal_moves or b.is_game_over():raise ValueError('Invalid move after '+b.fen())
            path=prefix+[idx]
            nxt=b.copy()
            nxt.push(child.move)
            yield dict(path=path,before=b.fen(),san=b.san(child.move),after=nxt.fen(),
                       comment=child.comment,prior=child.starting_comment,nags=sorted(child.nags))
            yield from visit(child,nxt,path)
    return list(visit(game,game.board(),[]))

