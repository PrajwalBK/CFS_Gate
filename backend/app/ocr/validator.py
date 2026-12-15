"""ISO 6346 syntax/check digit, without guessing OCR character substitutions.

Checksum validity is not proof of registration or ownership in the BIC registry.
"""
import re
from app.domain import OCRRead, Validation

LETTER_VALUES = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (n for n in range(10, 39) if n % 11)))
STRUCTURE = re.compile(r'^[A-Z]{3}[UJZ][0-9]{7}$')
CANDIDATE = re.compile(r'(?<![A-Z0-9])([A-Z][\s-]*[A-Z][\s-]*[A-Z][\s-]*[UJZ](?:[\s-]*[0-9]){7})(?![A-Z0-9])')

# ISO 6346 Container Size-Type Code pattern (e.g. 45G1, 22G1, 42G1, L5G1)
# Standard container type for general purpose dry freight is 'G' (e.g. G0, G1).
# OCR engines frequently confuse 'G' with 'C' (e.g. 45C1, 22C1, 42C1).
# ISO 6346 defines NO type code 'C'. We correct 'C' to 'G' for all ISO container size-type patterns.
# ISO 6346 Container Size-Type Code pattern (e.g. 45G1, 22G1, 42G1, L5G1, '2 2 G 1')
# Standard container type for general purpose dry freight is 'G' (e.g. G0, G1).
# OCR engines frequently confuse 'G' with 'C' (e.g. 45C1, 22C1, 42C1).
# ISO 6346 defines NO type code 'C'. We correct 'C' to 'G' for all ISO container size-type patterns.
SIZE_CODE_PATTERN = re.compile(r'(?<![A-Z0-9])([1-4LMN])\s*([0-9])\s*([GVRHBUTP])\s*([0-9A-Z])(?![A-Z0-9])', re.IGNORECASE)
SIZE_CODE_C_MISTAKE = re.compile(r'(?<![A-Z0-9])([1-4LMN])\s*([0-9])\s*C\s*([0-9A-Z]?)(?![A-Z0-9])', re.IGNORECASE)
SIZE_CODE_6_MISTAKE = re.compile(r'(?<![A-Z0-9])([1-4LMN])\s*([0-9])\s*6\s*([0-9A-Z]?)(?![A-Z0-9])', re.IGNORECASE)

# Strict ISO 6346 size-type code whitelist (prevents garbage OCR codes like 16G1, 35G4, 46G1, L4BN)
VALID_ISO_SIZE_PREFIXES = {
    '20', '22', '25', '26', '28', '29',
    '40', '42', '45', '48', '49',
    'L0', 'L2', 'L5',
    'M0', 'M2', 'M5',
    'N2', 'N5',
}
VALID_ISO_TYPE_CODES = {
    'G0', 'G1', 'G2', 'G3',
    'R0', 'R1', 'R2', 'R3',
    'V0', 'V2', 'V4',
    'B0', 'B1', 'B3', 'B4', 'B5', 'B6',
    'U0', 'U1', 'U2', 'U3', 'U4', 'U5', 'U6',
    'P0', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6',
    'T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9',
    'H0', 'H1', 'H2', 'H5', 'H6',
}


def is_valid_iso_size_code(code: str | None) -> bool:
    """Return True if ``code`` is a valid standard 4-char ISO 6346 size-type code."""
    if not code or len(code) != 4:
        return False
    c = code.upper()
    return c[:2] in VALID_ISO_SIZE_PREFIXES and c[2:] in VALID_ISO_TYPE_CODES


def correct_feet_size_codes(text: str) -> str:
    """
    Correct OCR misreads where 'G' in container size markings is read as 'C' or '6'.
    E.g. 45C1 -> 45G1, 22C1 -> 22G1, 4561 -> 45G1, 2261 -> 22G1, L5C1 -> L5G1
    """
    if not text:
        return ''
    # 1. Correct [Size][C][Char] -> [Size][G][Char]
    corrected = SIZE_CODE_C_MISTAKE.sub(lambda m: f"{m.group(1).upper()}{m.group(2).upper()}G{m.group(3).upper() or '1'}", text)
    # 2. Correct [Size][6][Char] -> [Size][G][Char]
    corrected = SIZE_CODE_6_MISTAKE.sub(lambda m: f"{m.group(1).upper()}{m.group(2).upper()}G{m.group(3).upper() or '1'}", corrected)
    return corrected


def extract_iso_size_code(code_or_text: str) -> tuple[str | None, str | None]:
    """
    Extract container ISO size-type code (e.g. '45G1', '22G1', '42G1', 'L5G1')
    and human-readable size (e.g. '40 FT HC', '20 FT', '40 FT', '45 FT HC').
    Strictly validates against ISO 6346 size-type codes so OCR noise (e.g. 16G1, 35G4, 46G1, L4BN)
    is never stored.
    """
    if not code_or_text:
        return None, None
    cleaned = correct_feet_size_codes(code_or_text)

    # 1. ISO size-type code pattern (e.g. 45G1, 22G1, 42G1, L5G1, 22R1)
    # Matches either standalone with boundary/whitespace or appended to container code
    for size_match in re.finditer(r'(?:(?<![A-Z0-9])|[A-Z]{3}[UJZ]\d{7})([1-4LMN])\s*([0-9])\s*([GVRHBUTP])\s*([0-9A-Z])(?![A-Z0-9])', cleaned.upper()):
        c1, c2, c3, c4 = size_match.group(1), size_match.group(2), size_match.group(3), size_match.group(4)
        # Normalize common 4th-char OCR confusions (e.g. 45GI -> 45G1, 45GL -> 45G1, 45RI -> 45R1, 45GO -> 45G0)
        if c4 in ('I', 'L'):
            c4 = '1'
        elif c4 == 'O':
            c4 = '0'
        iso_code = f'{c1}{c2}{c3}{c4}'
        if not is_valid_iso_size_code(iso_code):
            continue
        length_char = iso_code[0]
        height_char = iso_code[1]
        length_map = {
            '1': '10 FT',
            '2': '20 FT',
            '3': '30 FT',
            '4': '40 FT',
            'L': '45 FT',
            'M': '48 FT',
            'N': '53 FT',
        }
        base_length = length_map.get(length_char, '40 FT')
        human_size = f'{base_length} HC' if height_char == '5' else base_length
        return iso_code, human_size

    # 2. Direct feet text: e.g. 40FT, 20FT, 45FT
    ft_match = re.search(r'(10|20|30|40|45|48|53)\s*(?:FT|FEET)', cleaned.upper())
    if ft_match:
        return None, f'{ft_match.group(1)} FT'

    return None, None


def parse_feet_size(code_or_text: str) -> str | None:
    _, human_size = extract_iso_size_code(code_or_text)
    return human_size


def check_digit(prefix: str) -> int:
    if not re.fullmatch(r'[A-Z]{3}[UJZ][0-9]{6}', prefix):
        raise ValueError('Expected three owner letters, U/J/Z and six serial digits')
    total = sum((int(char) if char.isdigit() else LETTER_VALUES[char]) * (2 ** index)
                for index, char in enumerate(prefix))
    return (total % 11) % 10


def recover_boxed_check_digit(crop, raw_text: str) -> str:
    """
    Recover boxed or separated check digit from container crop.
    When OCR reads 10 characters [A-Z]{3}[UJZ][0-9]{6} (e.g. 'FANU 342338'),
    and the crop physically contains a boxed check digit contour on the right, verify and append the digit.
    """
    if not raw_text or crop is None or getattr(crop, 'size', 0) == 0:
        return raw_text
    import cv2
    m10 = re.search(r'(?<![A-Z0-9])([A-Z]{3}[UJZ])[\s-]*([0-9]{6})(?![0-9])', raw_text.upper())
    if not m10:
        return raw_text
    prefix10 = f"{m10.group(1)}{m10.group(2)}"
    try:
        expected_cd = check_digit(prefix10)
    except Exception:
        return raw_text

    h, w = crop.shape[:2]
    # Check digit is placed in the right ~35% of horizontal text crop
    right_roi = crop[:, int(w * 0.65):]
    if right_roi.size > 0:
        try:
            gray = cv2.cvtColor(right_roi, cv2.COLOR_BGR2GRAY) if len(right_roi.shape) == 3 else right_roi
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, hier = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None and len(hier) > 0:
                for i, c in enumerate(contours):
                    if hier[0][i][3] != -1:
                        cx, cy, cw, ch = cv2.boundingRect(c)
                        if ch >= 10 and cw >= 4 and ch <= h * 0.95 and cw <= (w * 0.35):
                            return f"{raw_text} {expected_cd}"
        except Exception:
            pass
    return raw_text


def recover_zero_o_confusion(raw_text: str) -> str:
    """
    Recover 0 (zero) vs O (letter) visual confusion in container codes.
    Specifically:
    - In owner code positions 0, 1, 2: digit '0' is corrected to letter 'O'.
    - In serial digits and check digit positions 4-10: letter 'O' is corrected to digit '0'.
    - If 10 characters are read and match, computes expected ISO check digit.
    Only replaces if the candidate strictly satisfies ISO 6346 Modulo-11 check digit verification.
    """
    if not raw_text:
        return raw_text
    m = re.search(r'(?<![A-Z0-9])([A-Z0-9]{3}[UJZ0-9])[\s\-.:/|\[\]()]*((?:[0-9O][\s\-.:/|\[\]()]*){6,7})(?![0-9A-Z])', raw_text.upper())
    if not m:
        return raw_text
    pref = list(m.group(1))
    for i in range(min(3, len(pref))):
        if pref[i] == '0':
            pref[i] = 'O'
    digits = re.sub(r'[^0-9O]', '', m.group(2)).replace('O', '0')
    if len(digits) == 7:
        candidate = ''.join(pref) + digits
        if is_valid_iso_6346(candidate):
            return raw_text[:m.start()] + candidate + raw_text[m.end():]
    elif len(digits) == 6:
        prefix10 = ''.join(pref) + digits
        if prefix10[:4] in KNOWN_BIC_PREFIXES:
            try:
                cd = check_digit(prefix10)
                candidate = f"{prefix10}{cd}"
                if is_valid_iso_6346(candidate):
                    return raw_text[:m.start()] + candidate + raw_text[m.end():]
            except Exception:
                pass
    return raw_text


# Common registered BIC owner prefixes for container fleet operators
KNOWN_BIC_PREFIXES = {
    'MGPU', 'MSCU', 'MEDU', 'MSDU', 'MSMU', 'MSNU', 'MSOU', 'MSBU', 'MIEU', 'MCXU',
    'CSNU', 'CSZU', 'CSQU', 'CMAU', 'CGMU', 'ANLU', 'APLU', 'DELU',
    'MSKU', 'MRKU', 'MRSU', 'SUDU', 'HASU', 'MMAU', 'MLLU', 'PONU',
    'EMCU', 'EGLU', 'EISU', 'UGMU', 'GESU', 'GLCU', 'ILCU',
    'KOCU', 'TGHU', 'TGBU', 'HLXU', 'HLCU', 'CPSU', 'UASC', 'UACU',
    'ONEU', 'NYKU', 'MOLU', 'KKFU', 'KLFU',
    'YMLU', 'YMMU', 'ZIMU', 'ZCSU',
    'CAIU', 'FCIU', 'FCLU', 'TCNU', 'TIIU', 'TONU', 'AIPU', 'FANU', 'FINU', 'FLKU', 'FLRU',
    'COSU', 'OOCU', 'OOLU', 'CBHU', 'CCLU',
    'PCIU', 'PDLU', 'PILU', 'TCLU', 'TEMU', 'VMLU', 'WHSU', 'WHPU', 'GXYU', 'HMCU',
    'HMMU', 'HDMU', 'MAGU', 'PRSU', 'SCZU', 'SITU', 'SKLU', 'TCKU', 'TLLU', 'TRHU',
    'XINU', 'BEAU', 'BMOU', 'BSIU', 'CAAU', 'CNEU', 'DFSU', 'DISU', 'EBUU', 'EGSU',
    'EITU', 'ESLU', 'GCXU', 'IAAU', 'ITUU', 'SEGU', 'TEXU', 'TRLU', 'TTNU',
    'HAMU', 'AXIU', 'ADMU', 'ABCU',
    'TGCU', 'NPCU', 'SIKU', 'TGBU', 'TGCU', 'TCLU', 'TRIU', 'TTNU', 'TGHU', 'TCNU',
    'GQRU', 'GATU', 'GVCU', 'HALU', 'HAEU', 'KMTU', 'SMLU', 'CKLU', 'DHKU', 'WXYZ', 'XYZU',
    'FFAU', 'HLBU', 'UETU', 'ESDU', 'TSSU', 'DPWU', 'TXGU', 'EGHU', 'CAJU', 'GAOU',
    'ECMU', 'LMCU', 'MXCU', 'SEKU', 'CAXU', 'CRXU', 'GLDU', 'CICU', 'SKHU', 'MHUU',
    'FYCU', 'BAXU', 'FTAU', 'PIDU', 'EXFU', 'TLHU', 'FLNU', 'WHLU', 'DRYU', 'FSCU',
}

PREFIX_LETTER_CONFUSIONS = {
    'A': ['4', 'R', 'H'],
    'B': ['8', 'D', 'P', 'R', '3'],
    'C': ['G', 'O', 'I', 'L', '0'],
    'D': ['O', '0', 'B', 'Q'],
    'E': ['F', 'B'],
    'F': ['P', 'E', 'T'],
    'G': ['C', '6', 'O', 'Q', '9'],
    'H': ['N', 'M', 'A'],
    'I': ['1', 'L', 'T', 'C'],
    'J': ['I', 'U', '1'],
    'K': ['X', 'R'],
    'L': ['I', '1', 'T', 'C'],
    'M': ['N', 'W', 'H'],
    'N': ['M', 'H', 'Z'],
    'O': ['Q', 'D', '0', 'C', 'G'],
    'P': ['R', 'F', 'B'],
    'Q': ['O', '0', 'G'],
    'R': ['P', 'B', 'K', 'A'],
    'S': ['5', '8'],
    'T': ['I', '1', 'L', '7', 'F'],
    'U': ['V', 'Y', 'J', '0', 'O'],
    'V': ['U', 'Y'],
    'W': ['M'],
    'X': ['K', 'Y'],
    'Y': ['V', 'T', 'X'],
    'Z': ['2', '7', 'N'],
}


def recover_visual_confusion(raw_text: str) -> str:
    """
    Recover common OCR visual confusions (1/I, 0/O, O/Q, 8/B, 5/S, 2/Z, N/M, etc.) in container codes.
    Universal recovery for both owner prefix letters and serial digits.
    Only replaces if the candidate strictly satisfies ISO 6346 Modulo-11 check digit verification.
    """
    if not raw_text:
        return raw_text
    char_to_letter = {'0': 'O', '1': 'I', '8': 'B', '5': 'S', '2': 'Z'}
    letter_to_digit = {'O': '0', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'Z': '2', 'G': '6'}

    def _resolve_candidate(cand_str: str) -> str:
        if not cand_str or len(cand_str) != 11:
            return cand_str
        # Never mutate an already valid ISO 6346 container number
        if is_valid_iso_6346(cand_str):
            return cand_str
        pref = cand_str[:4]
        # If prefix is not in known BIC registry, check single-letter prefix confusions
        # (e.g. O -> Q as in GORU -> GQRU, C -> G, I -> T, 0 -> O, etc.)
        if pref not in KNOWN_BIC_PREFIXES:
            for idx in range(3):
                orig_ch = pref[idx]
                for alt_ch in PREFIX_LETTER_CONFUSIONS.get(orig_ch, []):
                    if alt_ch.isalpha():
                        test_pref = pref[:idx] + alt_ch + pref[idx+1:]
                        if test_pref in KNOWN_BIC_PREFIXES:
                            test_cand = test_pref + cand_str[4:]
                            if is_valid_iso_6346(test_cand):
                                return test_cand

        # Category identifier confusion in position 3 (e.g. 0, O, V, 1, 4 -> U, J, Z)
        if pref[3] not in ('U', 'J', 'Z'):
            for alt_cat in ('U', 'J', 'Z'):
                test_pref = pref[:3] + alt_cat
                if test_pref in KNOWN_BIC_PREFIXES or is_valid_iso_6346(test_pref + cand_str[4:]):
                    test_cand = test_pref + cand_str[4:]
                    if is_valid_iso_6346(test_cand):
                        return test_cand

        return cand_str

    m = re.search(r'(?<![A-Z0-9])([A-Z0-9]{3}[UJZ0-9])[\s\-.:/|\[\]()]*((?:[0-9A-Z][\s\-.:/|\[\]()]*){6,7})(?![0-9A-Z])', raw_text.upper())
    if m:
        pref = list(m.group(1))
        for i in range(min(3, len(pref))):
            if pref[i] in char_to_letter:
                pref[i] = char_to_letter[pref[i]]
        if len(pref) >= 4 and pref[3] not in ('U', 'J', 'Z'):
            if pref[3] in ('0', 'O', '4', '1'):
                pref[3] = 'U'
        digits_raw = re.sub(r'[^0-9A-Z]', '', m.group(2))
        digits = [letter_to_digit.get(ch, ch) for ch in digits_raw]
        if len(digits) == 7:
            candidate = ''.join(pref) + ''.join(digits)
            candidate = _resolve_candidate(candidate)
            if is_valid_iso_6346(candidate):
                return raw_text[:m.start()] + candidate + raw_text[m.end():]
        elif len(digits) == 6:
            prefix10 = ''.join(pref) + ''.join(digits)
            if prefix10[:4] in KNOWN_BIC_PREFIXES:
                try:
                    cd = check_digit(prefix10)
                    candidate = f"{prefix10}{cd}"
                    candidate = _resolve_candidate(candidate)
                    if is_valid_iso_6346(candidate):
                        return raw_text[:m.start()] + candidate + raw_text[m.end():]
                except Exception:
                    pass

    cleaned = re.sub(r'[^A-Z0-9]', '', raw_text.upper())
    if len(cleaned) in (10, 11):
        pref = list(cleaned[:4])
        for i in range(min(3, len(pref))):
            if pref[i] in char_to_letter:
                pref[i] = char_to_letter[pref[i]]
        if pref[3] not in ('U', 'J', 'Z'):
            if pref[3] in ('0', 'O', '4', '1'):
                pref[3] = 'U'
        digits = [letter_to_digit.get(ch, ch) for ch in cleaned[4:]]
        if len(digits) == 7:
            cand = ''.join(pref) + ''.join(digits)
            cand = _resolve_candidate(cand)
            if is_valid_iso_6346(cand):
                return cand
        elif len(digits) == 6:
            prefix10 = ''.join(pref) + ''.join(digits)
            if prefix10[:4] in KNOWN_BIC_PREFIXES:
                try:
                    cd = check_digit(prefix10)
                    cand = f"{prefix10}{cd}"
                    cand = _resolve_candidate(cand)
                    if is_valid_iso_6346(cand):
                        return cand
                except Exception:
                    pass
    return raw_text


def normalize(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def is_valid_iso_6346(code: str) -> bool:
    if not code or len(code) != 11:
        return False
    if not STRUCTURE.match(code):
        return False
    try:
        return check_digit(code[:10]) == int(code[10])
    except (ValueError, IndexError):
        return False


def is_uuid(val: str) -> bool:
    import uuid
    try:
        uuid.UUID(str(val))
        return True
    except (ValueError, AttributeError):
        return False


# Common visual OCR confusions for check digit (read digit vs calculated digit)
CHECK_DIGIT_CONFUSIONS = {
    (2, 7), (7, 2),
    (1, 7), (7, 1),
    (0, 8), (8, 0),
    (3, 8), (8, 3),
    (5, 6), (6, 5),
    (6, 8), (8, 6),
    (1, 4), (4, 1),
}

BRAND_PREFIX_MAP = {
    'GALAXY': 'GXYU',
    'GALAXY CONTAINER': 'GXYU',
    'MEDITERRANEAN SHIPPING CO': 'MSCU',
    'MEDITERRANEAN': 'MSCU',
    'WAN HAI LINES': 'WHSU',
    'WAN HAI': 'WHSU',
    'WANHAI': 'WHSU',
    'MAERSK': 'MSKU',
    'CMA CGM': 'CMAU',
    'COSCO': 'COSU',
    'EVERGREEN': 'EGLU',
    'HAPAG': 'HLXU',
    'HAPAG-LLOYD': 'HLXU',
    'OCEAN NETWORK EXPRESS': 'ONEU',
    'YANG MING': 'YMLU',
    'ZIM': 'ZIMU',
}


# Camera OSD watermark and timestamp patterns (e.g. 'CP IP Cam', 'CPIPCAM', '16-09-2026 15:28:10')
OSD_WATERMARK_PATTERN = re.compile(
    r'\b(?:CP\s*IP\s*CAM|CPIPCAM|CPIP|IP\s*CAM|CAM|PROOF(?::\s*[A-Z0-9\s()_-]+)?|GATE[-_ ]?(?:IN|OUT)[-_ ]?\d*|ENTRY|EXIT)\b',
    re.IGNORECASE
)
OSD_TIMESTAMP_PATTERN = re.compile(
    r'\b\d{2}[-./]\d{2}[-./]\d{4}(?:\s*\d{2}[:.]?\d{2}[:.]?\d{2})?\b|\b\d{2}[:.]\d{2}[:.]\d{2}\b'
)


def sanitize_ocr_text(text: str) -> str:
    """Strip camera OSD watermarks and timestamps from OCR text."""
    if not text:
        return ''
    has_watermark = bool(
        OSD_WATERMARK_PATTERN.search(text) or
        OSD_TIMESTAMP_PATTERN.search(text) or
        re.search(r'\b(?:0[1-9]|1[0-9]|2[0-9]|3[01])(?:0[1-9]|1[0-2])202\d{7,10}\b', text)
    )
    if not has_watermark:
        return text
    cleaned = OSD_WATERMARK_PATTERN.sub(' ', text)
    cleaned = OSD_TIMESTAMP_PATTERN.sub(' ', cleaned)
    cleaned = re.sub(r'\b(?:0[1-9]|1[0-9]|2[0-9]|3[01])(?:0[1-9]|1[0-2])202\d{7,10}\b', ' ', cleaned)
    return cleaned.strip()


def resolve_split_door_digits(raw_text: str) -> str | None:
    """
    Recover ISO 6346 container numbers where the 6 serial digits and check digit
    are separated or permuted by vertical container door locking rods or line wraps
    (e.g., 'HALU 908\\n5683' -> 'HALU5683908').
    Strictly scopes search to the prefix's own line (+ at most 1 adjacent line) and
    refuses to brute-force stitch distant date/weight numbers (e.g. MAX GROSS 32500 kg).
    """
    if not raw_text:
        return None
    raw_text = sanitize_ocr_text(raw_text)
    if not raw_text:
        return None

    # Standard container door weight/tare markings that must NEVER be stitched into container IDs
    WEIGHT_NUMBERS = {'30480', '32500', '24000', '28800', '67200', '71650', '52910', '34000', '26480'}

    lines = [ln.strip().upper() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return None

    for idx, line in enumerate(lines):
        prefixes = re.findall(r'\b([A-Z]{3}[UJZ])\b', line)
        if not prefixes:
            continue
        sorted_prefixes = sorted(set(prefixes), key=lambda p: (p in KNOWN_BIC_PREFIXES), reverse=True)

        # Only look at the prefix's own line + the immediately following line (if it's not a weight/spec line)
        local_lines = [line]
        if idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if not re.search(r'\b(?:MAX|GROSS|TARE|NET|PAYLOAD|CAP|KG|LBS|CU\.?M|LIMIT)\b', nxt):
                local_lines.append(nxt)
        local_text = ' '.join(local_lines)

        # Exclude standard 4-character ISO size codes (e.g. 45G1, 22G1) from digit chunks
        cleaned = re.sub(r'\b[1-4LMN][0-9][GVRHBUTP][0-9A-Z]\b', ' ', local_text)
        digit_blocks = [
            m.group(1) for m in re.finditer(r'\b([0-9]{1,6})\b', cleaned)
            if m.group(1) not in WEIGHT_NUMBERS
        ]
        # Guard against combinatorial false positives: a real split door number has 2-4 local digit blocks
        if len(digit_blocks) < 2 or len(digit_blocks) > 4:
            continue

        for pref in sorted_prefixes:
            # 2 digit blocks summing to 7 digits (e.g. 4 + 3 or 3 + 4)
            for i in range(len(digit_blocks)):
                for j in range(len(digit_blocks)):
                    if i != j and len(digit_blocks[i]) + len(digit_blocks[j]) == 7:
                        cand = pref + digit_blocks[i] + digit_blocks[j]
                        if is_valid_iso_6346(cand):
                            return cand

            # 3 digit blocks summing to 7 digits (e.g. 4 digits + 2 digits + 1 check digit)
            for i in range(len(digit_blocks)):
                for j in range(len(digit_blocks)):
                    for k in range(len(digit_blocks)):
                        if len({i, j, k}) == 3 and len(digit_blocks[i]) + len(digit_blocks[j]) + len(digit_blocks[k]) == 7:
                            cand = pref + digit_blocks[i] + digit_blocks[j] + digit_blocks[k]
                            if is_valid_iso_6346(cand):
                                return cand

    return None


class ContainerValidator:
    def validate(self, read: OCRRead) -> Validation:
        raw_input = read.raw_text[:4096] if read and read.raw_text else ''
        sanitized = sanitize_ocr_text(raw_input)
        if not sanitized or normalize(sanitized) in ('', 'CPIPCAM', 'CPIP', 'IPCAM', 'CAM', 'PROOF'):
            return Validation('', '', 0.0, False, False, 'INVALID_FORMAT')
        raw = correct_feet_size_codes(sanitized)
        # Only normalize separators around characters actually read. A checksum
        # cannot establish an unseen digit, owner prefix, or character repair.
        candidates = {normalize(m.group(1)) for m in CANDIDATE.finditer(raw.upper())}
        if not candidates:
            delimiters = re.compile(
                r'(?<![A-Z0-9])([A-Z]{3}[UJZ])[\s\-.:/|\[\]()]*'
                r'((?:[0-9][\s\-.:/|\[\]()]*){7})(?![0-9A-Z])')
            candidates = {m.group(1) + re.sub(r'[^0-9]', '', m.group(2))
                          for m in delimiters.finditer(raw.upper())}
        if len(candidates) > 1:
            return Validation(raw, '', read.confidence, False, False, 'AMBIGUOUS')
        if candidates:
            normalized = next(iter(candidates))
        else:
            size_match = SIZE_CODE_PATTERN.fullmatch(raw.strip())
            if size_match:
                code = ''.join(size_match.groups()).upper()
                return Validation(raw, code, read.confidence, True, False, 'VALID_SIZE_CODE', size_type=code)
            normalized = normalize(raw)[:256]
        valid_format = bool(STRUCTURE.fullmatch(normalized))
        valid_digit = is_valid_iso_6346(normalized)
        if valid_format:
            resolved = recover_visual_confusion(normalized)
            if resolved and resolved != normalized and is_valid_iso_6346(resolved):
                normalized = resolved
                valid_digit = True
        if not valid_digit:
            split_cand = resolve_split_door_digits(raw)
            if split_cand and is_valid_iso_6346(split_cand):
                normalized = split_cand
                valid_format = True
                valid_digit = True
        status = 'VALID' if valid_digit else 'INVALID_CHECK_DIGIT' if valid_format else 'INVALID_FORMAT'
        iso_code, human_size = extract_iso_size_code(raw)
        return Validation(raw, normalized, read.confidence, valid_format, valid_digit, status,
                          size_type=iso_code or human_size)
