#!/usr/bin/env python3
"""
Wikipedia entry crawler script
"""

import requests
import json
import time
from typing import List, Set, Tuple, Dict
import random
from tqdm import tqdm
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock


class WikipediaCrawler:
    def __init__(self, target_count: int = 20000):
        """
        Initialize crawler
        
        Args:
            target_count: Target number of entries (default 20000)
        """
        self.target_count = target_count
        self.entries: Dict[str, Dict[str, str]] = {}  # {entry_key: {"title": str, "lang": str}}
        self.api_url = "https://{lang}.wikipedia.org/w/api.php"
        self.headers = {
            "User-Agent": "WikipediaCrawler/1.0 (https://github.com/yourusername/wikipedia-crawler)"
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.entries_lock = Lock()  # Lock for thread-safe access to entries
        
    def get_random_pages(self, lang: str = "en", limit: int = 500, max_retries: int = 3) -> List[str]:
        """
        Get random page list with retry mechanism
        
        Args:
            lang: Language code (en/zh)
            limit: Number of pages per request
            max_retries: Maximum number of retry attempts
            
        Returns:
            List of page titles
        """
        params = {
            "action": "query",
            "format": "json",
            "list": "random",
            "rnnamespace": 0,  # Only get pages from main namespace
            "rnlimit": limit
        }
        
        for attempt in range(max_retries):
            try:
                response = self.session.get(
                    self.api_url.format(lang=lang),
                    params=params,
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                
                if "query" in data and "random" in data["query"]:
                    return [page["title"] for page in data["query"]["random"]]
                return []
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                    print(f"Connection error for {lang}, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"Error fetching random pages for {lang} after {max_retries} attempts: {e}")
                    return []
            except Exception as e:
                print(f"Error fetching random pages for {lang}: {e}")
                return []
        
        return []
    
    def get_all_pages(self, lang: str = "en", limit: int = 500) -> List[str]:
        """
        Get all pages list (via allpages API)
        
        Args:
            lang: Language code (en/zh)
            limit: Number of pages per request
            
        Returns:
            List of page titles
        """
        params = {
            "action": "query",
            "format": "json",
            "list": "allpages",
            "apnamespace": 0,
            "aplimit": limit,
            "apfilterredir": "nonredirects"  # Exclude redirect pages
        }
        
        try:
            response = self.session.get(
                self.api_url.format(lang=lang),
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            if "query" in data and "allpages" in data["query"]:
                return [page["title"] for page in data["query"]["allpages"]]
            return []
        except Exception as e:
            print(f"Error fetching page list for {lang}: {e}")
            return []
    
    def get_main_subjects(self, lang: str = "en") -> Dict[str, List[str]]:
        """
        Get Wikipedia main subject areas (Browse by subject) and their related category keywords
        
        Returns:
            Dictionary mapping main subject to list of category keywords
        """
        subjects = {
            "en": {
                "Culture and the arts": ["Arts", "Literature", "Music", "Film", "Visual arts", "Architecture", "Culture", "Entertainment", "Theatre", "Dance"],
                "Geography and places": ["Geography", "Countries", "Cities", "Places", "Regions", "Continents", "Oceans", "Mountains", "Rivers"],
                "Health and fitness": ["Health", "Medicine", "Fitness", "Diseases", "Anatomy", "Physiology", "Nutrition", "Public health"],
                "History and events": ["History", "Historical", "Events", "Wars", "Battles", "Ancient", "Medieval", "Modern history", "Timeline"],
                "Human activities": ["Activities", "Sports", "Games", "Recreation", "Hobbies", "Lifestyle", "Food", "Drink", "Travel"],
                "Mathematics and logic": ["Mathematics", "Math", "Logic", "Statistics", "Algebra", "Geometry", "Calculus", "Number theory"],
                "Natural and physical sciences": ["Science", "Biology", "Chemistry", "Physics", "Astronomy", "Earth sciences", "Geology", "Ecology", "Nature"],
                "People and self": ["People", "Biography", "Person", "Self", "Psychology", "Personality", "Human", "Individual"],
                "Philosophy and thinking": ["Philosophy", "Thinking", "Ethics", "Metaphysics", "Logic", "Epistemology", "Ideology"],
                "Reference works": ["Reference", "Bibliography", "Encyclopedia", "Dictionary", "Glossary", "Index", "List"],
                "Religion and belief systems": ["Religion", "Religious", "Belief", "Faith", "Theology", "Spirituality", "Mythology"],
                "Society and social sciences": ["Society", "Social", "Sociology", "Politics", "Economics", "Law", "Education", "Anthropology", "Psychology"],
                "Technology and applied sciences": ["Technology", "Engineering", "Computer", "Software", "Internet", "Electronics", "Innovation", "Applied science"]
            },
            "zh": {
                "文化与艺术": ["艺术", "文学", "音乐", "电影", "视觉艺术", "建筑", "文化", "娱乐", "戏剧", "舞蹈"],
                "地理与地方": ["地理", "国家", "城市", "地方", "地区", "大陆", "海洋", "山脉", "河流"],
                "健康与健身": ["健康", "医学", "健身", "疾病", "解剖", "生理", "营养", "公共卫生"],
                "历史与事件": ["历史", "历史性", "事件", "战争", "战役", "古代", "中世纪", "现代史", "时间线"],
                "人类活动": ["活动", "体育", "游戏", "娱乐", "爱好", "生活方式", "食品", "饮料", "旅行"],
                "数学与逻辑": ["数学", "逻辑", "统计", "代数", "几何", "微积分", "数论"],
                "自然科学": ["科学", "生物学", "化学", "物理学", "天文学", "地球科学", "地质", "生态", "自然"],
                "人物与自我": ["人物", "传记", "个人", "自我", "心理学", "人格", "人类", "个体"],
                "哲学与思想": ["哲学", "思想", "伦理", "形而上学", "逻辑", "认识论", "意识形态"],
                "参考工具": ["参考", "书目", "百科全书", "词典", "词汇表", "索引", "列表"],
                "宗教与信仰": ["宗教", "信仰", "神学", "灵性", "神话"],
                "社会与社会科学": ["社会", "社会学", "政治", "经济", "法律", "教育", "人类学", "心理学"],
                "技术与应用科学": ["技术", "工程", "计算机", "软件", "互联网", "电子", "创新", "应用科学"]
            }
        }
        return subjects.get(lang, subjects["en"])
    
    def map_category_to_subject(self, categories: List[str], lang: str = "en") -> str:
        """
        Map page categories to main subject area
        
        Args:
            categories: List of category names
            lang: Language code
            
        Returns:
            Main subject area name
        """
        subjects = self.get_main_subjects(lang)
        
        # Count matches for each subject
        subject_scores = {}
        for subject, keywords in subjects.items():
            score = 0
            for category in categories:
                category_lower = category.lower()
                for keyword in keywords:
                    if keyword.lower() in category_lower:
                        score += 1
                        break
            if score > 0:
                subject_scores[subject] = score
        
        # Return subject with highest score, or "Other" if no match
        if subject_scores:
            return max(subject_scores.items(), key=lambda x: x[1])[0]
        return "Other" if lang == "en" else "其他"
    
    def get_category_list(self, lang: str = "en") -> List[str]:
        """
        Get list of available categories
        
        Args:
            lang: Language code (en/zh)
            
        Returns:
            List of category names
        """
        categories = {
            "en": [
                # Science & Nature
                "Category:Science", "Category:Biology", "Category:Chemistry", 
                "Category:Physics", "Category:Astronomy", "Category:Mathematics",
                "Category:Medicine", "Category:Earth sciences",
                # History & Geography
                "Category:History", "Category:Geography", "Category:Countries",
                "Category:Cities", "Category:Ancient history", "Category:World War II",
                # Arts & Culture
                "Category:Arts", "Category:Literature", "Category:Music",
                "Category:Film", "Category:Visual arts", "Category:Architecture",
                "Category:Philosophy", "Category:Religion",
                # Technology & Engineering
                "Category:Technology", "Category:Computer science", 
                "Category:Engineering", "Category:Internet", "Category:Software",
                # Social Sciences
                "Category:Politics", "Category:Economics", "Category:Law",
                "Category:Education", "Category:Psychology", "Category:Sociology",
                # Life & Lifestyle
                "Category:Food and drink", "Category:Sports", "Category:Games",
                "Category:Entertainment", "Category:Transport", "Category:Business"
            ],
            "zh": [
                # Science & Nature
                "Category:科学", "Category:生物学", "Category:化学",
                "Category:物理学", "Category:天文学", "Category:数学",
                "Category:医学", "Category:地球科学",
                # History & Geography
                "Category:历史", "Category:地理", "Category:国家",
                "Category:城市", "Category:古代史", "Category:第二次世界大战",
                # Arts & Culture
                "Category:艺术", "Category:文学", "Category:音乐",
                "Category:电影", "Category:视觉艺术", "Category:建筑",
                "Category:哲学", "Category:宗教",
                # Technology & Engineering
                "Category:技术", "Category:计算机科学",
                "Category:工程学", "Category:互联网", "Category:软件",
                # Social Sciences
                "Category:政治", "Category:经济", "Category:法律",
                "Category:教育", "Category:心理学", "Category:社会学",
                # Life & Lifestyle
                "Category:食品", "Category:体育", "Category:游戏",
                "Category:娱乐", "Category:交通", "Category:商业"
            ]
        }
        return categories.get(lang, categories["en"])
    
    def _get_pages_categories_batch_with_session(self, lang: str, titles: List[str], session: requests.Session) -> Dict[str, List[str]]:
        """
        Internal method: Get categories for multiple pages using a specific session (thread-safe)
        """
        if not titles:
            return {}
        
        # Wikipedia API allows up to 50 titles per request
        batch_size = 50
        results = {}
        
        for i in range(0, len(titles), batch_size):
            batch_titles = titles[i:i + batch_size]
            titles_str = "|".join(batch_titles)
            
            params = {
                "action": "query",
                "format": "json",
                "titles": titles_str,
                "prop": "categories",
                "cllimit": 10,  # Get up to 10 categories per page
                "clnamespace": 14  # Category namespace
            }
            
            try:
                response = session.get(
                    self.api_url.format(lang=lang),
                    params=params,
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                
                if "query" in data and "pages" in data["query"]:
                    for page_id, page_data in data["query"]["pages"].items():
                        page_title = page_data.get("title", "")
                        categories = []
                        if "categories" in page_data:
                            for cat in page_data["categories"]:
                                cat_title = cat.get("title", "")
                                if cat_title.startswith("Category:"):
                                    categories.append(cat_title.replace("Category:", ""))
                        results[page_title] = categories
                
                time.sleep(0.1)  # Small delay between batches
            except Exception as e:
                # If batch fails, mark all pages as having no categories
                for title in batch_titles:
                    if title not in results:
                        results[title] = []
        
        return results
    
    def get_pages_categories_batch(self, lang: str = "en", titles: List[str] = None) -> Dict[str, List[str]]:
        """
        Get categories for multiple pages in batch (more efficient)
        
        Args:
            lang: Language code (en/zh)
            titles: List of page titles (max 50 per request)
            
        Returns:
            Dictionary mapping page title to list of category names
        """
        return self._get_pages_categories_batch_with_session(lang, titles, self.session)
    
    def get_page_categories(self, lang: str = "en", title: str = None) -> List[str]:
        """
        Get categories for a specific page (single page version)
        
        Args:
            lang: Language code (en/zh)
            title: Page title
            
        Returns:
            List of category names (without "Category:" prefix)
        """
        if not title:
            return []
        
        result = self.get_pages_categories_batch(lang, [title])
        return result.get(title, [])
    
    def get_category_members(self, lang: str = "en", category: str = None, limit: int = 500) -> Tuple[List[str], str]:
        """
        Get pages under a category
        
        Args:
            lang: Language code (en/zh)
            category: Category name (e.g., "Category:Science")
            limit: Number of pages per request
            
        Returns:
            Tuple of (list of page titles, category name)
        """
        if not category:
            categories = self.get_category_list(lang)
            category = random.choice(categories)
        
        params = {
            "action": "query",
            "format": "json",
            "list": "categorymembers",
            "cmtitle": category,
            "cmnamespace": 0,
            "cmlimit": limit
        }
        
        try:
            response = self.session.get(
                self.api_url.format(lang=lang),
                params=params,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            if "query" in data and "categorymembers" in data["query"]:
                pages = [page["title"] for page in data["query"]["categorymembers"]]
                return pages, category
            return [], category
        except Exception as e:
            print(f"Error fetching category {category} for {lang}: {e}")
            return [], category
    
    def crawl(self, en_ratio: float = 0.5) -> Dict[str, Dict[str, str]]:
        """
        Crawl entries
        
        Args:
            en_ratio: Ratio of English entries (default 0.5, i.e., 50% English, 50% Chinese)
            
        Returns:
            Dictionary of entries
        """
        en_target = int(self.target_count * en_ratio)
        zh_target = self.target_count - en_target
        
        print(f"Starting crawl, target: {en_target} English entries, {zh_target} Chinese entries")
        
        # Crawl English entries using random pages (multithreaded)
        print("\nCrawling English entries...")
        en_progress = tqdm(total=en_target, desc="English", unit="entries", ncols=80)
        
        def process_pages_batch(pages_batch):
            """Process a batch of pages and return entries"""
            new_entries = {}
            
            # Filter out already processed pages (thread-safe check)
            pages_to_process = []
            with self.entries_lock:
                for page in pages_batch:
                    entry_key = f"en:{page}"
                    if entry_key not in self.entries:
                        pages_to_process.append(page)
            
            if not pages_to_process:
                return {}
            
            for page in pages_to_process:
                entry_key = f"en:{page}"
                
                # Double-check (in case another thread added it while we were processing)
                with self.entries_lock:
                    if entry_key in self.entries:
                        continue
                
                new_entries[entry_key] = {
                    "title": page,
                    "lang": "en"
                }
            
            return new_entries
        
        # Use thread pool for parallel processing
        max_workers = 5  # Number of parallel threads
        batch_size = 50  # Pages per batch
        
        while len([e for e in self.entries.values() if e["lang"] == "en"]) < en_target:
            # Get random pages
            pages = self.get_random_pages("en", limit=500)
            
            # Filter out already processed pages
            new_pages = []
            for page in pages:
                entry_key = f"en:{page}"
                with self.entries_lock:
                    if entry_key not in self.entries:
                        new_pages.append(page)
            
            if not new_pages:
                time.sleep(0.3)
                continue
            
            # Process pages in batches with thread pool
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for i in range(0, len(new_pages), batch_size):
                    batch = new_pages[i:i + batch_size]
                    future = executor.submit(process_pages_batch, batch)
                    futures.append(future)
                
                for future in as_completed(futures):
                    try:
                        batch_entries = future.result()
                        with self.entries_lock:
                            for entry_key, entry_data in batch_entries.items():
                                if entry_key not in self.entries:
                                    self.entries[entry_key] = entry_data
                                    current_en = len([e for e in self.entries.values() if e["lang"] == "en"])
                                    en_progress.update(1)
                                    en_progress.set_postfix({"collected": current_en})
                    except Exception as e:
                        print(f"Error processing batch: {e}")
            
            time.sleep(0.2)  # Small delay between batches
        en_progress.close()
        
        # Crawl Chinese entries (Simplified Chinese) using random pages (multithreaded)
        print("\nCrawling Chinese entries (Simplified Chinese)...")
        zh_progress = tqdm(total=zh_target, desc="Chinese (Simplified)", unit="entries", ncols=80)
        
        def process_pages_batch_zh(pages_batch):
            """Process a batch of pages and return entries"""
            new_entries = {}
            
            # Filter out already processed pages (thread-safe check)
            pages_to_process = []
            with self.entries_lock:
                for page in pages_batch:
                    entry_key = f"zh:{page}"
                    if entry_key not in self.entries:
                        pages_to_process.append(page)
            
            if not pages_to_process:
                return {}
            
            for page in pages_to_process:
                entry_key = f"zh:{page}"
                
                # Double-check (in case another thread added it while we were processing)
                with self.entries_lock:
                    if entry_key in self.entries:
                        continue
                
                new_entries[entry_key] = {
                    "title": page,
                    "lang": "zh"
                }
            
            return new_entries
        
        # Use thread pool for parallel processing
        max_workers = 5  # Number of parallel threads
        batch_size = 50  # Pages per batch
        
        while len([e for e in self.entries.values() if e["lang"] == "zh"]) < zh_target:
            # Get random pages
            pages = self.get_random_pages("zh", limit=500)
            
            # Filter out already processed pages
            new_pages = []
            for page in pages:
                entry_key = f"zh:{page}"
                with self.entries_lock:
                    if entry_key not in self.entries:
                        new_pages.append(page)
            
            if not new_pages:
                time.sleep(0.3)
                continue
            
            # Process pages in batches with thread pool
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                for i in range(0, len(new_pages), batch_size):
                    batch = new_pages[i:i + batch_size]
                    future = executor.submit(process_pages_batch_zh, batch)
                    futures.append(future)
                
                for future in as_completed(futures):
                    try:
                        batch_entries = future.result()
                        with self.entries_lock:
                            for entry_key, entry_data in batch_entries.items():
                                if entry_key not in self.entries:
                                    self.entries[entry_key] = entry_data
                                    current_zh = len([e for e in self.entries.values() if e["lang"] == "zh"])
                                    zh_progress.update(1)
                                    zh_progress.set_postfix({"collected": current_zh})
                    except Exception as e:
                        print(f"Error processing batch: {e}")
            
            time.sleep(0.2)  # Small delay between batches
        zh_progress.close()
        
        print(f"\nCrawl completed! Total collected: {len(self.entries)} entries")
        print(f"  English: {len([e for e in self.entries.values() if e['lang'] == 'en'])}")
        print(f"  Chinese: {len([e for e in self.entries.values() if e['lang'] == 'zh'])}")
        
        return self.entries
    
    def save_to_json(self, filename: str = "wiki_entries.json"):
        """
        Save to JSON file
        
        Args:
            filename: Output filename
        """
        entries_list = sorted(self.entries.values(), key=lambda x: (x["lang"], x["title"]))
        
        data = {
            "total": len(entries_list),
            "english_count": len([e for e in entries_list if e["lang"] == "en"]),
            "chinese_count": len([e for e in entries_list if e["lang"] == "zh"]),
            "entries": entries_list
        }
        
        filepath = f"data/{filename}"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\nEntries saved to: {filepath}")
    
    def save_to_txt(self, filename: str = "wiki_entries.txt"):
        """
        Save to text file (one entry per line)
        
        Args:
            filename: Output filename
        """
        entries_list = sorted(self.entries.values(), key=lambda x: (x["lang"], x["title"]))
        filepath = f"data/{filename}"
        
        with open(filepath, "w", encoding="utf-8") as f:
            for entry in entries_list:
                # Format: lang:title
                f.write(f"{entry['lang']}:{entry['title']}\n")
        
        print(f"Entries saved to: {filepath}")


def main(target_count: int = 20000, en_ratio: float = 0.5):
    """Main function"""
    print("=" * 60)
    print("Wikipedia Entry Crawler")
    print("=" * 60)
    
    # Create crawler instance, target 20K entries
    crawler = WikipediaCrawler(target_count=target_count)
    
    # Start crawling (50% English, 50% Chinese)
    crawler.crawl(en_ratio=en_ratio)
    
    # Save results
    crawler.save_to_json("wiki_entries.json")
    crawler.save_to_txt("wiki_entries.txt")
    
    print("\nDone!")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--target_count", type=int, default=100000, help="Target number of entries")
    parser.add_argument("--en_ratio", type=float, default=0.8, help="Ratio of English entries")
    args = parser.parse_args()
    main(args.target_count, args.en_ratio)
