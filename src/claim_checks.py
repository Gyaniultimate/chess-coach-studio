"""Conservative claim filters. Passing these does not prove free-form prose."""
import re,chess
from .strategic import structure
SAN=re.compile(r'(?<!\w)(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?|O-O(?:-O)?)[+#]?(?!\w)')
def screen(mode,p,b,text):
    errors=[]
    low=text.lower()
    if re.search(r'\b(sicilian|caro.kann|french defense|ruy lopez|nimzo|gambit|opening called|variation of|italian game|indian defense|london system|english opening|pirc|scandinavian|[a-e]\d\d)\b',low):
        errors.append("opening attribution reserved for lookup")
    if mode=='hint':return errors
    if re.search(r'\b(?:wins?|winning|picks up|gains?) (?:the |a |an )?(?:rook|bishop|knight|queen|pawn|material|exchange)\b',low):
        errors.append("unsupported material outcome")
    if re.search(r'\b(?:forced|only legal|must play|has to play)\b',low) and b.legal_moves.count()!=1:
        errors.append('unproved forced line')
    if re.search(r'\b\d+\.{1,3}\s*[a-hKQRBNO]',text):
        errors.append('unattributed move history')
    if mode=='analyst':
        options={o['san']:o for o in p['options']}
        if len(options)<2:errors.append('insufficient candidates')
        if not p.get('within_30_at_both') and 'both searches' in low:
            errors.append('no two-search agreement')
        # Resolve each explicitly introduced reply against its nearest root.
        active=None
        for token in re.finditer(r'(?<!\w)(?:'+SAN.pattern+r'|[a-h][1-8][+#]?)(?!\w)',text):
            san=token.group()
            prefix=text[:token.start()]
            if active and prefix.endswith('controls '):
                line=b.copy()
                root=line.parse_san(active)
                line.push(root)
                if san in chess.SQUARE_NAMES and chess.parse_square(san) not in line.attacks(root.to_square):
                    errors.append('candidate does not control square')
                continue
            if re.search(r'(?:reply|replies|answer|answers|responds|followed by|then)(?: with)?\s*$',prefix,re.I):
                if not active or san not in options[active].get('legal_captures_of_mover',[]):
                    errors.append("reply outside candidate branch")
                    continue
                line=b.copy()
                line.push_san(active)
                if san not in {line.san(m) for m in line.legal_moves}:errors.append("illegal continuation")
            elif san in options and not re.search(r'\b(?:on|to|from|controls|attacks|of)\s*$',prefix,re.I):
                active=san
            elif SAN.fullmatch(san):errors.append('unsupported analyst continuation')
        return errors
    f=p['played']
    m=b.parse_san(f['san'])
    a=b.copy()
    a.push(m)
    if not p.get('stronger_line') and re.search(r'\bstockfish\b|\bsecond choice\b|\bboth searches\b',low):errors.append('unprovided engine ranking')
    for sq in re.findall(r'controls? (?:central (?:squares?|space) (?:on )?|central )?([a-h][1-8])\b',low):
        if chess.parse_square(sq) not in a.attacks(m.to_square):errors.append('unsupported square control')
    if re.search(r'\bdevelops (?:the |a )?(?:knight|bishop)\b',low) and f['piece'] in ('bishop','knight') and chess.square_rank(m.from_square)!=(0 if b.turn else 7):
        errors.append('repeat move described as development')
    if re.search(r'\brecaptures\b',low):
        old=b.copy()
        if not old.move_stack or not b.is_capture(m) or old.peek().to_square!=m.to_square or not old.is_capture(old.pop()):
            errors.append('unsupported recapture')
    allowed={f['san'],*f.get('legal_captures_of_mover',[]),*p.get('stronger_line',[]),p.get('possible_reply')}
    if set(SAN.findall(text))-allowed:errors.append('unsupported SAN')
    if re.search(r"\b(?:plays?|replies(?: with)?|responds with|can play|can now play|answer with|may play|could play|can reply with|can answer with)\s+([a-h][1-8])\b",text):
        for san in re.findall(r"\b(?:plays?|replies(?: with)?|responds with|can play|can now play|answer with|may play|could play|can reply with|can answer with)\s+([a-h][1-8])\b",text):
            if san not in allowed:errors.append("unsupported pawn move")
    other='Black' if b.turn else 'White'
    if re.search(other+r"(?: plays| moves|['’]s)\s+"+re.escape(f['san'])+r'(?!\w)',text):
        errors.append('wrong mover')
    if not a.is_check() and re.search(r'\b(?:gives check|delivers check|with check|checks the king)\b',low):
        errors.append('false check')
    if re.search(r'\b(?:blocks|blocking) (?:the )?check',low) and (not b.is_check() or m.to_square in b.checkers() or f['piece']=='king'):
        errors.append("capture or king escape is not interposition")
    if "off the back rank" in low and chess.square_rank(m.from_square)!=(0 if b.turn else 7):
        errors.append('piece already developed')
    if re.search(r'\b(?:creates?|has|the|this|your|pushing) (?:a )?passed pawn\b',low) and not structure(a,b.turn)['passed']:
        errors.append('no friendly passed pawn')
    for file in re.findall(r'\bopen ([a-h])-file',low):
        if file not in structure(a,b.turn)['open_files']:errors.append('file has pawns')
    if re.search(r'connect(?:s|ing)? (?:the |your )?rooks',low):
        rooks=a.pieces(chess.ROOK,b.turn)
        if not any(a.attacks(s)&rooks for s in rooks):errors.append('rooks not connected')
    if b.is_en_passant(m) and 'en passant' not in low:errors.append('missing en passant')
    if 'stronger_line' in p:
        if re.search(r'\b(?:after this|then|followed by|can reply with)\s+'+re.escape(p['stronger_line'][0]),text,re.I):
            errors.append("alternative used as reply")
    return errors

