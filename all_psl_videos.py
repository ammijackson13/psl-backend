import os
import time
import re
import requests
import urllib.request
import urllib.parse
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# --- Configuration ---
SAVE_PATH = 'PSL_Videos' 
os.makedirs(SAVE_PATH, exist_ok=True)

def create_driver():
    options = webdriver.ChromeOptions()
    options.add_argument('--start-maximized')
    options.add_argument('--disable-blink-features=AutomationControlled')
    options.add_experimental_option("excludeSwitches", ["enable-automation", "enable-logging"])
    options.add_experimental_option('useAutomationExtension', False)
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=options)
    
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver

def get_clean_word(url):
    last_part = url.strip('/').split('/')[-1]
    clean_word = re.sub(r'^\d+-', '', last_part) 
    return clean_word.strip().upper()

def download_video(driver, url, full_path):
    """
    CloudFront 403 Bypass with URL Encoding and Session Persistence
    """
    session = requests.Session()
    for cookie in driver.get_cookies():
        session.cookies.set(cookie['name'], cookie['value'])

    # Special characters (++, #, spaces) ko handle karne ke liye encoding
    url_parts = url.rsplit('/', 1)
    encoded_url = f"{url_parts[0]}/{urllib.parse.quote(url_parts[1])}"

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Referer': driver.current_url,
        'Accept': '*/*',
        'Connection': 'keep-alive',
        'Origin': 'https://psl.org.pk'
    }
    
    try:
        # Step 1: Try with Requests
        r = session.get(encoded_url, headers=headers, stream=True, timeout=30)
        
        # Step 2: Agar 403 aaye, toh Urllib Backup (aksar CloudFront ise allow kar deta hai)
        if r.status_code == 403:
            req = urllib.request.Request(encoded_url, headers=headers)
            with urllib.request.urlopen(req) as response, open(full_path, 'wb') as out_file:
                out_file.write(response.read())
            return True

        r.raise_for_status()
        with open(full_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)
        return True

    except Exception as e:
        print(f"\n      [X] Download Failed: {e}")
        if os.path.exists(full_path): os.remove(full_path)
        return False

def main():
    driver = create_driver()
    wait = WebDriverWait(driver, 15)
    
    try:
        print(">>> System Started. Accessing PSL Dictionary...")
        driver.get('https://psl.org.pk/dictionary')
        time.sleep(5)

        # 78 categories target karne ke liye behtar selection
        all_links = driver.find_elements(By.XPATH, "//a[contains(@href, '/dictionary/')]")
        cat_links = sorted(list(set([l.get_attribute('href') for l in all_links if re.search(r'/\d+-', l.get_attribute('href'))])))

        print(f">>> Found {len(cat_links)} categories.")

        for cat_url in cat_links:
            cat_name = cat_url.strip('/').split('/')[-1]
            cat_dir = os.path.join(SAVE_PATH, cat_name)
            os.makedirs(cat_dir, exist_ok=True)

            # Pehle se maujood files check karna (Zero size files ko ignore karna)
            existing_files = [f.upper().replace('.MP4', '') for f in os.listdir(cat_dir) if os.path.getsize(os.path.join(cat_dir, f)) > 0]
            
            print(f"\n>>> Category: {cat_name} | Already Done: {len(existing_files)}")

            driver.get(cat_url)
            time.sleep(3)
            
            video_elements = driver.find_elements(By.CSS_SELECTOR, "a[href*='/dictionary/']")
            video_urls = list(set([ve.get_attribute('href') for ve in video_elements if ve.get_attribute('href') != cat_url]))

            for v_url in video_urls:
                pure_name = get_clean_word(v_url)
                
                # Agar file pehle se hai toh skip
                if pure_name in existing_files:
                    continue

                try:
                    driver.get(v_url)
                    time.sleep(2) # Page load hone ka waqt
                    
                    # Video source nikalna
                    video_tag = wait.until(EC.presence_of_element_located((By.TAG_NAME, "video")))
                    src = video_tag.get_attribute('src') or driver.find_element(By.TAG_NAME, "source").get_attribute("src")

                    if src:
                        # Windows file system ke liye safe name
                        safe_name = re.sub(r'[\\/*?:"<>|]', "", pure_name)
                        file_name = f"{safe_name}.mp4"
                        f_path = os.path.join(cat_dir, file_name)
                        
                        print(f"      [..] Downloading: {file_name}", end="\r")
                        if download_video(driver, src, f_path):
                            print(f"      [✓] Success: {file_name}      ")
                            time.sleep(2) # Rate limit se bachne ke liye gap
                        
                except Exception as e:
                    print(f"\n      [!] Error on {pure_name}: Skipping...")
                    continue

    finally:
        print("\n>>> All tasks finished or interrupted.")
        driver.quit()

if __name__ == "__main__":
    main()