import random
import os
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIGURATION ==========
TARGET_HEIGHT = 48  # Increased from 32 for better Arabic script recognition
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ========== EXPANDED WORD LISTS ==========
# Common Arabic words for generating diverse text
ARABIC_WORDS = [
    "من", "إلى", "على", "أن", "في", "هو", "هي", "نحن", "هم", "كان", "عند", "هذا", "هذه",
    "التي", "الذي", "قال", "مثل", "بعد", "قبل", "يوم", "عام", "وقت", "ساعة", "دقيقة",
    "كتاب", "قلم", "مدرسة", "جامعة", "طالب", "أستاذ", "علم", "درس", "فهم", "شرح", "عمل",
    "كبير", "صغير", "جميل", "قبيح", "سريع", "بطيء", "قريب", "بعيد", "جديد", "قديم",
    "محمد", "أحمد", "علي", "حسن", "حسين", "فاطمة", "خديجة", "زينب", "مريم", "عائشة",
    "المغرب", "مصر", "السعودية", "تونس", "الجزائر", "فلسطين", "لبنان", "الأردن", "سوريا",
    "الدار البيضاء", "الرباط", "فاس", "مراكش", "طنجة", "أكادير", "مكناس", "تطوان", "وجدة",
    "مدينة", "قرية", "شارع", "ميدان", "بيت", "غرفة", "مكتب", "مطبخ", "حديقة", "سيارة",
    "طائرة", "قطار", "باص", "دراجة", "هاتف", "حاسوب", "برنامج", "شبكة", "إنترنت", "معلومات",
    "ماء", "خبز", "لحم", "خضر", "فواكه", "تفاح", "برتقال", "موز", "عنب", "فراولة", "بطيخ",
    "صباح", "مساء", "ليل", "نهار", "شمس", "قمر", "نجوم", "سماء", "أرض", "بحر", "نهر", "جبل",
    "الله", "رسول", "دين", "صلاة", "صوم", "زكاة", "حج", "مسجد", "قرآن", "سنة", "عيد", "رحمة",
    "عدل", "صدق", "أمانة", "إخلاص", "تقوى", "خوف", "رجاء", "حب", "كره", "رضا", "غضب",
    "عين", "يد", "رجل", "رأس", "قلب", "عقل", "لسان", "أذن", "أنف", "فم", "أسنان", "شعر",
    "طويل", "قصير", "سمين", "نحيف", "قوي", "ضعيف", "غني", "فقير", "سيد", "خادم", "ملك", "وزير",
    "سوق", "متجر", "بائع", "مشتري", "ثمن", "سعر", "ربح", "خسارة", "فلوس", "درهم", "دولار", "يورو",
    "أبيض", "أسود", "أحمر", "أخضر", "أزرق", "أصفر", "بنفسجي", "رمادي", "بني", "وردي",
    "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة",
    "مائة", "ألف", "ملايين", "مليار", "عدد", "رقم", "كمية", "وزن", "طول", "عرض", "ارتفاع",
    "سهل", "جبل", "وادي", "صحراء", "غابة", "نهر", "بحيرة", "محيط", "جزيرة", "قارة",
    "تاريخ", "زمن", "مستقبل", "ماضي", "حاضر", "قرن", "عصر", "جيل", "حديث", "قديم",
    "سلام", "أهلا", "مرحبا", "شكرا", "عفوا", "لو سمحت", "تفضل", "بارك الله", "يعطيك الصحة"
]

DARIJA_WORDS = [
    "كلشي", "مزيان", "لاباس", "شنو", "أخبارك", "واش", "نعم", "لا", "ماشي", "واخا", "بزاف",
    "شوية", "بصح", "هاد", "داك", "هادي", "داكشي", "هنا", "تمنا", "هناك", "لي", "دال", "با",
    "ما", "شي", "واحد", "جوج", "تلاطة", "ربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة", "عشرة",
    "دار", "دير", "فعل", "قول", "مشي", "جي", "خرج", "دخل", "قعد", "نعس", "فاق", "بغي", "كره",
    "كبير", "صغير", "زوين", "قبيح", "سخون", "بارد", "طويل", "قصير", "قوي", "ضعيف",
    "دراري", "بنات", "رجال", "نسا", "صحاب", "عائلة", "والدين", "خو", "خت", "ولد", "بنت",
    "دابا", "غدا", "أمس", "هادي", "ليلة", "نهار", "صباح", "مسا", "عشية",
    "سوق", "متجر", "قيسارية", "حانوت", "زنقة", "شارع", "مدينة", "دوار", "بلاد", "دار",
    "كول", "شراب", "ما", "قهوة", "أتاي", "حليب", "زبيب", "جوزة", "تفاح", "لفراولة",
    "طوموبيل", "باص", "طاكسي", "ماطو", "بيلسي", "كرانة", "ديريكت",
    "ميرسي", "سلام", "أهلا", "مرحبا", "الله يجازيك", "بارك الله", "الله إسامحك",
    "مليح", "مزيان", "زوين", "برك", "بزاف", "شحال", "قداش", "شحال", "بنية", "مابغيتش",
    "بغيت", "نبغي", "كتبغي", "كتبغيه", "كتبغيها", "كتبغينا", "كتبغيهم",
    "ولاه", "ولات", "ولاو", "كنت", "كنتي", "كان", "كانت", "كنا", "كنتم", "كانو",
    "دابا", "توا", "دوك ساعات", "مورا", "قبل", "من بعد", "تالي", "دحمان",
    "هاد الشي", "داك الشي", "شنو هادا", "أشنو هادشي", "واش هادشي", "هادشي مزيان", "هادشي ماشي مزيان"
]

# ========== TEXT GENERATION FUNCTIONS ==========
def generate_arabic_text(min_len=5, max_len=50):
    """Generate random Arabic text from word list"""
    num_words = random.randint(2, 8)
    words = random.sample(ARABIC_WORDS, min(num_words, len(ARABIC_WORDS)))
    return " ".join(words)

def generate_darija_text(min_len=3, max_len=40):
    """Generate random Darija text from word list"""
    num_words = random.randint(2, 8)
    words = random.sample(DARIJA_WORDS, min(num_words, len(DARIJA_WORDS)))
    return " ".join(words)

def generate_isolated_word():
    """Pick a random isolated word"""
    return random.choice(ARABIC_WORDS + DARIJA_WORDS)

def generate_number_text():
    """Generate random number/date formats"""
    patterns = [
        f"{random.randint(0, 999999):06d}",
        f"٠١٢٣٤٥٦٧٨٩"[random.randint(0,9):random.randint(1,10)],
        f"رقم {random.randint(1, 999)}",
        f"العدد {random.randint(1, 999)}",
        f"سنة {random.randint(1900, 2026)}",
        f"التاريخ {random.randint(1,28)}/{random.randint(1,12)}/{random.randint(2020,2026)}",
        f"الساعة {random.randint(0,23)}:{random.randint(0,59):02d}",
        f"درهم {random.randint(1, 9999)}",
        f"الهاتف 06{random.randint(10000000, 99999999)}",
        f"السعر {random.randint(1, 999)}.{random.randint(0,99):02d} درهم",
        f"العمر {random.randint(1, 100)} سنة",
        f"الصفحة {random.randint(1, 500)}",
        f"الوزن {random.randint(1, 200)} كلغ",
        f"الطابق {random.randint(0, 20)}",
        f"الغرفة {random.randint(1, 999)}"
    ]
    return random.choice(patterns)

def generate_long_text():
    """Generate longer Arabic text (30-120 chars)"""
    words = random.sample(ARABIC_WORDS, random.randint(8, 20))
    return " ".join(words)

def generate_short_text():
    """Generate short Arabic/Darija text (2-10 chars)"""
    shorts = ["مرحبا", "شكرا", "أهلا", "بخير", "نعم", "لا", "ماشي", "واخا", "بزاف", "شوية",
             "سلام", "آسف", "عفوا", "بنت", "ولد", "واحد", "هنا", "هناك", "فوق", "تحت",
             "حنا", "نحن", "أنت", "أنتي", "هو", "هي", "هم", "هن", "أنا", "إياك"]
    return random.choice(shorts)

# ========== FONT HANDLING ==========
def get_available_fonts():
    """List available Arabic fonts on system"""
    font_candidates = [
        "C:/Windows/Fonts/NotoNaskhArabic-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/traditionalarabic.ttf",
        "C:/Windows/Fonts/simplifiedarabic.ttf",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/GeezaPro.ttf",
        None
    ]
    available = [f for f in font_candidates if f is None or os.path.exists(f)]
    return [f for f in available if f is not None] or [None]

def get_font(size):
    """Get random available font with given size"""
    available = get_available_fonts()
    font_path = random.choice(available) if available else None
    try:
        return ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
    except:
        return ImageFont.load_default()

# ========== IMAGE GENERATION ==========
def generate_single_image(text, index):
    """Generate single image with all specified augmentations"""
    # 1. Font size (20-48px, step 2)
    font_size = random.choice(range(20, 49, 2))
    font = get_font(font_size)
    
    # 2. Padding (5-25px)
    padding = random.randint(5, 25)
    
    # 3. Determine background parameters
    bg_gradient = random.random() < 0.1
    if bg_gradient:
        top_color = random.randint(220, 255)
        bottom_color = random.randint(220, 255)
        fill_color = (top_color + bottom_color) // 2
    else:
        bg_color = random.choice([255, random.randint(240, 254), random.randint(220, 240)])
        fill_color = bg_color
    
    # 4. Get text size
    temp_img = Image.new('L', (1, 1))
    draw = ImageDraw.Draw(temp_img)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    
    # 5. Create image with padding
    img_w = text_w + 2 * padding
    img_h = text_h + 2 * padding
    
    if bg_gradient:
        img = Image.new('L', (img_w, img_h))
        draw = ImageDraw.Draw(img)
        for y in range(img_h):
            color = int(top_color + (bottom_color - top_color) * (y / img_h))
            draw.line([(0, y), (img_w, y)], fill=color)
    else:
        img = Image.new('L', (img_w, img_h), color=bg_color)
    
    # 6. Draw text (centered)
    draw = ImageDraw.Draw(img)
    x = (img_w - text_w) // 2
    y = (img_h - text_h) // 2
    draw.text((x, y), text, fill=0, font=font)
    
    # 7. Gaussian noise (70% of images, 0-8% intensity)
    if random.random() < 0.7:
        noise_intensity = random.uniform(0, 0.08)
        img_array = np.array(img)
        noise = np.random.normal(0, noise_intensity * 255, img_array.shape)
        img = Image.fromarray(np.clip(img_array + noise, 0, 255).astype(np.uint8))
    
    # 8. Contrast adjustment (20% of images, 0.8-1.2)
    if random.random() < 0.2:
        contrast = random.uniform(0.8, 1.2)
        img = ImageEnhance.Contrast(img).enhance(contrast)
    
    # 9. Rotation (30% of images, -5 to +5 degrees)
    if random.random() < 0.3:
        rotation = random.uniform(-5, 5)
        img = img.rotate(rotation, fillcolor=int(fill_color), resample=Image.Resampling.BICUBIC)
    
    # 10. Gaussian blur (20% of images, 0.3-0.8 radius)
    if random.random() < 0.2:
        blur_radius = random.uniform(0.3, 0.8)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    
    # 11. Erosion/Dilation (5% of images)
    if random.random() < 0.05:
        img_array = np.array(img)
        kernel = np.ones((2, 2), np.uint8)
        if random.random() < 0.5:
            img_array = cv2.erode(img_array, kernel, iterations=1)
        else:
            img_array = cv2.dilate(img_array, kernel, iterations=1)
        img = Image.fromarray(img_array)
    
    # 12. Resize to fixed height
    new_width = int(img.width * TARGET_HEIGHT / img.height)
    img = img.resize((new_width, TARGET_HEIGHT), Image.Resampling.LANCZOS)
    
    # Save to temp
    os.makedirs("data/temp", exist_ok=True)
    img_path = f"data/temp/img_{index:05d}.png"
    img.save(img_path)
    return img_path, text

# ========== DATASET GENERATION ==========
def generate_dataset(total=10000):
    """Generate full 10k dataset with diverse texts"""
    print(f"Generating {total} images...")
    
    # Category targets (10k total)
    CATEGORY_TARGETS = {
        'arabe_standard': 2500,
        'darija': 2500, 
        'mots_isoles': 1500,
        'chiffres': 1500,
        'phrases_longues': 1000,
        'phrases_courtes': 1000
    }
    
    metadata = []
    index = 0
    
    # Generate unique texts for each category
    for category, target in CATEGORY_TARGETS.items():
        print(f"  Generating {target} images for {category}...")
        for _ in tqdm(range(target), desc=category):
            if category == 'arabe_standard':
                text = generate_arabic_text()
            elif category == 'darija':
                text = generate_darija_text()
            elif category == 'mots_isoles':
                text = generate_isolated_word()
            elif category == 'chiffres':
                text = generate_number_text()
            elif category == 'phrases_longues':
                text = generate_long_text()
            elif category == 'phrases_courtes':
                text = generate_short_text()
            else:
                text = "نص عربي"
            
            # Limit text length to 120 characters
            if len(text) > 120:
                text = text[:120]
            if len(text) < 3:
                text = "نص"
                
            path, label = generate_single_image(text, index)
            metadata.append({"image_path": path, "label": label, "category": category})
            index += 1
    
    return metadata

def split_and_save(metadata):
    """Split into train/val/test and save files"""
    print("\nSplitting data (70/15/15)...")
    train, temp = train_test_split(metadata, test_size=0.3, random_state=RANDOM_SEED)
    val, test = train_test_split(temp, test_size=0.5, random_state=RANDOM_SEED)
    
    # Create directories
    for folder in ['train', 'val', 'test']:
        os.makedirs(f"data/{folder}", exist_ok=True)
    os.makedirs("metadata", exist_ok=True)
    
    # Move images and save CSVs
    def process_split(meta, folder):
        new_meta = []
        for item in tqdm(meta, desc=f"Processing {folder}"):
            old = item['image_path']
            new = f"data/{folder}/{os.path.basename(old)}"
            if os.path.exists(new):
                os.remove(new)
            os.rename(old, new)
            item['image_path'] = new
            # Get image dimensions
            try:
                with Image.open(new) as img:
                    item['width'] = img.width
                    item['height'] = img.height
            except:
                item['width'] = 0
                item['height'] = TARGET_HEIGHT
            new_meta.append(item)
        pd.DataFrame(new_meta).to_csv(f"metadata/{folder}.csv", index=False)
        return new_meta
    
    train = process_split(train, 'train')
    val = process_split(val, 'val')
    test = process_split(test, 'test')
    
    # Cleanup temp
    import shutil
    if os.path.exists("data/temp"):
        shutil.rmtree("data/temp")
    
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return train, val, test

def generate_vocab(train_meta):
    """Generate vocabulary from training labels"""
    all_text = ''.join([item['label'] for item in train_meta])
    chars = sorted(set(all_text))
    # Add common special characters
    for c in [' ', '.', '!', '؟', ',', ';', ':', '0','1','2','3','4','5','6','7','8','9','/','-','٠','١','٢','٣','٤','٥','٦','٧','٨','٩']:
        if c not in chars:
            chars.append(c)
    vocab = {char: i+1 for i, char in enumerate(sorted(chars))}
    vocab['blank'] = 0
    with open("vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"Vocabulary: {len(vocab)} characters")
    return vocab

def print_stats(metadata):
    """Print final statistics"""
    print("\n" + "="*50)
    print("FINAL STATISTICS")
    print("="*50)
    cats = {}
    for item in metadata:
        cats[item['category']] = cats.get(item['category'], 0) + 1
    for cat, count in cats.items():
        print(f"   {cat}: {count} ({count*100/len(metadata):.1f}%)")
    
    # Check uniqueness
    labels = [item['label'] for item in metadata]
    unique = len(set(labels))
    print(f"   Unique texts: {unique} out of {len(labels)}")
    
    widths = [Image.open(i['image_path']).width for i in metadata]
    print(f"   Image width: min={min(widths)}, max={max(widths)}, avg={sum(widths)/len(widths):.1f}")
    print(f"   Image height: {TARGET_HEIGHT}px (fixed)")
    print("="*50)

# ========== MAIN ==========
def main():
    os.makedirs("metadata", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    metadata = generate_dataset(10000)
    train, val, test = split_and_save(metadata)
    generate_vocab(train)
    print_stats(metadata)
    
    print("\nDATASET COMPLETE!")
    print("Structure: ocr_arabic_10k/{data/, metadata/, vocab.json, ...}")
    print("Note: Increased height to 48px for better Arabic script recognition.")

if __name__ == "__main__":
    main()