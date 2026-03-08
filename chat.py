import nltk
import string
import random
import json
from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.probability import FreqDist
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings


intents = {
    "intents" : [
        {
            "tag": "greeting",
            "patterns": ["Hi", "Hello", "Hey", "Good Morning", "Good Evening", "Hey Dude!"],
            "response": ["Hello! I can help you explore popular travel destination around the world", "Hi there! Ask me about famous places to visit in different countries", "Hey Dude! Would you like to explore any country you want to visit I will help you"],
            "context_set": ""
        },
        {
            "tag": "country_india",
            "patterns": ["I like to explore India", "india", "tell me about India", "I am excited to explore in india", "I will want to visit india", "places in india", "What are the beautiful spot in india?", "What are the famous places in india?"],
            "response": ["India is a popular travel destination known for its rich culture, history, and diversity. Famous places include the Taj Mahal, Jaipur Palace, Mumbai India gates, TamilNadu Temples, Banglore IT Industries, Kerala Hills, and etc..", "There are lot of cities you want to explore in India like ,1.TamilNadu: famous for temples, 2.Kerala: famous for temples, 3.Andra Pradesh: famous for Temples, 4.Karnataka: IT Industries, 5:Maharastra: famous for Business work, 6.Delhi: famous for UNESCO world heritage, 7: Punjab: famous for India's Granary, So etc..", "India is famous for heritage, festivals, and cusine"],
            "context_set": ""
        },
        {
            "tag": "country_usa",
            "patterns": ["I like to explore USA", "USA", "tell me about usa", "I am excited to explore in USA", "I will want to visit USA", "places in USA", "What are the beautiful spot in USA?", "What are the famous places in USA?"],
            "response": ["USA is popular for Innovation(Silicon Valley), Hollywood enteriment in Los Angeles(California), and iconic landmarks like the Statue of Liberty in Newyork, and Grand Canyon in northwestern Arizona",
                         "In Iconic Cities and culture you can visit,  1.New York: Times square, Central Park;  2.San Francisco: Golden Gate Bridge, Alcatraz; 3.Washington: White House, National Mall, monuments; 4.Los Angeles: Hollywood, beaches, theme parks; 5: Los Vegas: The Strip, Casinos entertainment; 6. New Orleans: Jazz, unique cusine, historic french Quarter",
                         "Natural Wonders you can visit in usa is, 1.Grand Canyon National park: iconic natural landmark; 2.Yellowstone National park: geothermal features and wildlife; 3.Zion National park: Renowned for its steep sandstone cliffs; 4.Galcier National Park, knnown stunning mountain scenery"],
            "context_set": ""
        },
        {
            "tag": "country_canada",
            "patterns": ["I like to explore Canada", "canada", "tell me about Canada", "I am excited to explore in canada", "I will want to visit Canada", "places in Canada", "What are the beautiful spot in Canada?", "What are the famous places in Canada?"],
            "response": ["Canada is vast, stunning natural landscapes including the Rocky Mountains, Niagara Falls, and the Largest coastline globally maple syrup production, and ice hockey", 
                         "Iconic Location in Canada: 1. Nigara Falls(Ontario): most popular spot, powerful Hoursehoe falls; 2: Vancouver, British Columbia: Stanley Park, Granville island; 3.Tornoto,Ontario: CN Tower, Cosmpolitan atmosphere; 4.Montreal, Quebec: Famous for Old Montreal's cobblestone streets and french-english culture; 5.Quebec City, Quebec: historic chateau frontenac and a european culture; 6.Ottawa, Ontario: Capital of Canada known for parliament hill and rideau canal",""
                        "Unique Experience in Canada: 1.Whistler(British Columbia): premier destination for skiing and mountain adventure; 2.Churchill(manitoba):known as Polar Bear Capital of the world; 3.Peggy's Cove(Nova Scotia):Famous for picturesque lighthouse on granite rocks; 4.Butchart Gardens(Victoria, British Columbia): Renowned, sprawling floral gardens." ],
            "context_set": ""
        },
        {
            "tag": "country_germany",
            "patterns": ["I like to explore Germany", "germany", "tell me about Germany", "I am excited to explore in germany", "I will want to visit germany", "places in germany", "What are the beautiful spot in germany?", "What are the famous places in germany?", "tourism in germany", "germany travel guide", "i want to know about germany"],
            "response": ["Germany is globally renowed for its high-end engineering, producing top automotive brands like BMW, Mercedes-Benz, Prosche, and Audi. It is fmous for rich history(berlin wall, castles)",
                        "Iconic Landmarks & Castles: 1.Neuschwanstein Castle(Bavaria): A 19th century Romanesque Revival palace on rugged hill inspiring the Disney Sleeping Beauty castle; 2: Brandenburg Gate(Berlin): An 18th century neoclassical monument, serving symbol of both divison during Cold war and now, german unity; 3.Cologne Cathedral(cologne): A UNESCO world heritage site; 4.Heidelberg Castle(Heidelberg): Romantic red sandstone ruins overlooking the Neckar River",
                        "Historic Cities: 1.Berlin:Capital city, known for history, art scene, and landmarks like reichstag, museum island; 2.Munich:Bavarian culture, beer halls like Hofbrauhaus, and the annual oktoberfest; 3.Hamburg:mjor port city with maritime atmosphere, fmaous for miniatur wunderland; 4.Dresden:Famed for Baroque architecutre, such as frauenkirche and the semperoper; 5.Nuremberg:Known for medieval Old Town, the Kaiserburg Castle, and its significance during Holy Roman Empire"],
            "context_set": ""
        },
        {
            "tag": "country_netherlands",
            "patterns": ["I like to explore Netherlands", "netherlands", "tell me about Netherlands", "I am excited to explore in netherlands", "I will want to visit netherlands", "places in netherlands", "What are the beautiful spot in netherlands?", "What are the famous places in Netherlands?", "tourism in netherlands", "netherlands travel guide", "i want to know about netherlands"],
            "response": ["Netherlands is globally renowned for iconic landscape of windmills, colorful tulip fields and extensive canal network, particularly in Amsterdam.",
                        "Cities & Culture in Netherlands : 1.Amsterdam:Canals, Anne Frank House, Rijksmuseum, Van Gogh Museum, Red Light District; 2.Rotterdam:Modern architecture, Markthal; 3.THe Hague:Political center, Binnenhof, Peace Palace, Scheveningen beach; 4.Utrecht:Historic canals with unique wharves, lively student city; 5.Haarlem:Historic center, close to coast; 6.Delft:Famous for Delftware pottery, Vermeer's city",
                        "Nature & History : 1:Keukenhof Gardens: World;s largest flower garden; 2.Zaanse Schans: Windmills, wooden house, traditional crafts; 3.Kinderdijk: UNESCO site with iconic windmills; 4.Giethoorn:Venice of the Netherlands, car-free canals, thatched house; 5.Hoge Veluwe Park:Largest national park, home to the kroller muller museum"],
            "context_set": ""
        },
        {
            "tag": "country_russia",
            "patterns": ["I like to explore russia", "russia", "tell me about russia", "I am excited to explore in russia", "I will want to visit russia", "places in russia", "What are the beautiful spot in russia?", "What are the famous places in russia?"],
            "response": ["Russia is vast size, harsh winters, rich culture(literature, ballet, music), iconic onion-domed architecture like St.Basil;s, powerful natural resources(oil, gas, forests), unique geography(Lake Baikal, siberia), and contributions like the periodic Table, alongside cultural exports like Matryoshka dolls, vodka and caviar",
                        "Iconic Landmarks & cities Russia: 1.Red Square & St.Basil's Cathedral(Moscow):The heart of Russia, famous for its colorful onion domes and historic significane; 2.The kremline(Moscow):The official residence of the president and armoury chamber; 3.State Hermitage Museum(St.Petersburg):Housed in winter palace, it one of world's largest art museums; 4.Bolshoi Theatre(Moscow):world renowned venue for opera and ballet; 5.Kazan Kremlin(Kazan):A UNESCO wirkd Geu=rutage sute reoresebtubg the intersection of Tatar and Russian cultures.",
                        "Natural Wonders & Scenic Spots: 1.Lake Baikal(Siberia): The world;s deepest and oldest freshwater lake; 2.Mounr Elbrus(Caucasus):The highest peak in Europe; 3.Sochi:Black Sea resort city; 4.Kizhi Island:Renowned for its unique, historic woodent churches.",
                        "Cultural & Historic Routes: 1.The Golden Ring:Ring of ancient cities northeast of Moscow,, feature classic russian architecutre and hsitory; 2.Moscow Metro: Famous for its stunning, art-filled, and grand stations."],
            "context_set": ""
        },
        {
            "tag": "country_japan",
            "patterns": ["I like to explore japan", "japan", "tell me about japan", "I am excited to explore in japan", "I will want to visit japan", "places in japan", "What are the beautiful spot in japan?", "What are the famous places in japan?"],
            "response": ["Japan is a unique blend of ancient traditions and futuristic innovation. featuring iconic landmarks like Mount Fuji, cherry blossoms(sakura), and bullet trains(shinkansen). It is global leader in robotics and electronics",
                         "Iconic Landmarks & Natural Wonders in Japan: 1.Mount Fuji:Japan's highest mountain, visible from Tokyo on clear days popular for climbing; 2.Arashiyama Bamboo Grove(Kyoto): Serene, world-famous natural forest path; 3.Shirakawa-go:A UNESCO site famous for trandition farmhouse-style rooftops"
                         "Top cities to visit: 1.Tokyo:Capital city, combining modern skyscrapers with traditional temples; 2.Kyoto:The cultural heart, with over 1,000 years of history and thousands of temples; 3.Osaka:known Japan's Kitchen, Famed for street food and the landmarks osaka castle; 4.Hiroshima:Known for Peace Memorial Park and Museum, highlighting history",
                         "Temples, Shrines & History: 1.Fushimi inari-taisha(Kyotot): Known it thousands of vermilion torii gates winding up a mountain; 2.Kinkaku-ji(Kyoto): The stunning Golden Pavilion Temeple Surrounded by a beautiful garden; 3.Senso-ji(Tokyo): Tokyo's oldest temple, located in the historic Asakusa district"],
            "context_set": ""
        },
        {
            "tag": "country_uk",
            "patterns": ["I like to explore united kingdom", "united kingdom", "tell me about united kingdom", "I am excited to explore in united kingdom", "I will want to visit united kingdom", "places in UK", "What are the beautiful spot in united kingdom?", "What are the famous places in united kingdom?", "tourism in uk", "uk travel guide", "i want to know about uk"],
            "response": ["United Kingdom is world renowned for its rich history, iconic landmarks like Big Ben and Stonehenge, the Royal Family, and a profound cultural impact spanning literature, music, and education",
                        "Top Cities and Landmarks in UK: 1.London:The British Museum, London Eye, Big Ben, and Westminster Abbey; 2.Edinburgh:Edinburgh Castle and the Royal Mile; 3.Bath:Famous for its Roman-build baths and Georgian architecture; 4.York:Known for historic walls and cathedral",
                        "Iconic Historical and Scenic Sites: 1.Stonehenge:Prehistoric monument in Wiltshire; 2.The Cotswords:Picturesque villages and countryside; 3.The Cotswolds:Picturesque village and Countryside; 4.Lake District National Park:Famous for its lakes and mountains; 5.Giant's Causeway:Unique geological formations in Northern Ireland; 6.Scottish Highlands:Scenic, mountainous region; 7.Windsor Castle: Historic royal residence",
                        "Cultural and Unique spots: 1.Stratford-upon-Avon: Birthplace of William Shakespeare; 2.Oxford & Cambridge: Renowened university cities; 3.Isle of Skye: Known for the Fairy Glen; 4.White Cliffs of Dover: Iconic coastal Landmarks."],
            "context_set": ""
        },
        {
            "tag": "country_australia",
            "patterns": ["I like to explore australia", "australia", "tell me about australia", "I am excited to explore in australia", "I will want to visit australia", "places in Australia", "What are the beautiful spot in australia?", "What are the famous places in australia?"],
            "response":["Australia Iconic city landmark like Sydney opera house & Harbour Bridge, natural wonders such as the Great Barrier Reef, Uluru, the Blue Mountains, and the Great Ocean Road, plus vibrant cities like Melbourne(arts, coffee) and Perth, plus wildlife haves like Kangaroo Island",
                        "Iconic Landmarks & Cities Australia: 1.Sydney, NSW: the famous Opera House, Harbour Bridge, Bondi Beach, and Darling Harbour; 2.Melbourne:Known for its arts, coffee, laneways(Hosier Lane), and vibrant culture; 3.Brisbane:Offers a mix of urban spohistication and natural beauty; 4.Perth:A sunny, vibrant coastal city with beaches and city life",
                        "Natural Wonders Australia: 1.Great Barrier Reef: World's largest coral reef system; 2.Uluru(Ayers Rock): Sacred sandstone monolith in the Red Centre, rich in indigenous culture; 3.Blue Mountains: Dramatic scenery, canyons, and eucalyptus forests near sydney; 4.Great Ocean ROad & Twelve Apostles: A stunning ocastal drive with dramatic rock formation",
                        "Islands & Wildlife: 1.Kangaroo Island: Abundant wildlife, stunning coastlines, Seal Bay; 2.Rottnest Island: Home to the adorable quokka; 3.Whitsunday Islands:White sand beaches and turquoise waters, gateway to the Reef."],
            "context_set": ""
        },
        {
            "tag": "country_uae",
            "patterns": ["I like to explore UAE", "UAE", "tell me about UAE", "I am excited to explore in UAE", "I will want to visit UAE", "places in UAE", "What are the beautiful spot in UAE?", "What are the famous places in UAE?"],
            "response": ["United Arab Emirates is globally renowned for its rapid development, luxurious lifestyle,and ultramodern architectures",
                         "Cities and Attraction in Dubai: 1.Burj Khalifa: Tallest building with observation decks; 2.Dubai Mall: Massive shopping and entertainment complext, including an aquarium; 3.Palm Jumeirah: Iconic man-made island; 4.Dubai Miracle Garden: Large, elaborate floral displays; 5.Museum of the Future:Architectural marvel and exhibition space; 6.Aquaventure Waterpark:Large waterpark with numerous slides; 7.The Dubai Fountain: Captivating water show",
                         "Cities and Attraction in Abu Dhabi: 1.Sheikh Zayed Grand Mosque: Massive, artistic, and religious landmark; 2.Yas Island: Hub for entertainment, including Ferrari World; 3.Louvre Abu Dhabi: World-class art museum",
                         "Cities and Attraction in Other Emirates: 1.Sharjah: Known as cultural capital, featuring museums and heritages sites; 2.Ras AI Khaimah: Offers mountainous terrain, hiking, and adventure; 3.Fujairah: Famous for the AI-Bidyah Mosque and beaches"],
            "context_set": ""
        },
        {
            "tag": "country_switzerland",
            "patterns": ["I like to explore switzerland", "Switzerland", "tell me about switzerland", "I am excited to explore in switzerland", "I will want to visit Switzerland", "places in Switzerland", "What are the beautiful spot in switzerland?", "What are the famous places in switzerland?"],
            "response": ["Switzerland is famous for its stunning Alpine scenery, luxury watches, world-class chocolate and cheese(fondue, raclette), neutrality in foreign policy, efficient public transport(trains), high quality of life, and international banking",
                         "Iconic Alpine & Nautre Spots in Switzerland: 1.Zermatt & The Matterhorn: Famous for skiing, hiking and iconic pyramid shaped mountain; 2.Jungfraujoch & jungfrau Region: Known Top of Europe, altitude railway station and glacier; 3.Lauterbrunnen: A valley famous for 72 waterfalls and dramatic cliff walls; 4.Rhine Falls:Europe's largest waterfall, located near Schaffhausen; 5.Mount Pilatus & Mount Rigi: Popular peaks near Lucerne, offerneing cogwheel trains and panoramic views",
                         "Famous Cities & Towns: 1.Lucerne:Known for medieval Chapel Bridge, lake and lakeside cafes; 2.Interlaken: known as the adventure capital, nestled between lake thun and lake brienz; 3.Zurich:A hub of culture,shopping(Bahnhofstrasse),and the lindt Home of chocolate; 4.Bern:The capital city with UNESCO listed Old Town and the bear park."],
            "context_set": ""
        },
        {
            "tag": "country_newzealand",
            "patterns": ["I like to explore NewZealand", "new zealand", "tell me about NewZealand", "I am excited to explore in NewZealand", "I will want to visit NewZealand", "places in NewZealand", "What are the beautiful spot in NewZealand?", "What are the famous places in NewZealand?"],
            "response": ["New Zealand is world renowned for its dramatic, diverse landscapes from glacial mountains to geothermal wonders making a premier destination for adventure sports like bungy jumping and hiking",
                         "North Islnd Highlights in New Zealand: 1.Rotorua: Geothermal acitivy and rich Maori culture; 2.Auckland: City of Sails with Sky Tower, harbors, and nearby Waiheke Island; 3.Waitomo: Famous for its magical glowworm caves; 4.Tongariro National Park: Volcanic landscapes, Tongario Alpine Crossing and filming location for Lord of rings; 5.Hobbiton(Matamata):A must for LOTR fans, with its preserved movie set",
                         "South Island Highlights in New Zealand: 1.Queenstown: Adventure capital(bungee jumping, skiing) with stunning lake and mountain views; 2.Milford Sound(Fiordland NP): Breathtaking fjords, waterfalls, and cruises; 3.Franz Josef & Fox Glaciers: Accessible glaciers for walks and helicopter tours; 4.Abel Tasman National Park: Golden beaches, kayaking, and coastla tracks"],
            "context_set": ""
        },
        {
            "tag": "country_italy",
            "patterns": ["I like to explore Italy", "italy", "tell me about italy", "I am excited to explore in italy", "I will want to visit italy", "places in italy", "What are the beautiful spot in Italy?", "What are the famous places in Italy?", "tourism in italy", "italy travel guide", "i want to know about italy"],
            "response": ["Top Iconic Destination in Italy: 1.Rome: The Eternal City is essential for first-time visitors, featuring the Colosseum, Vatican City, and Trevi Fountain; 2. Florence (Tuscany): The birthplace of the Renaissance, offering the Uffizi Gallery, Ponte Vecchio, and the stunning Duomo; 3.Venice: A unique city on water famous for Gondola rides on the Grand Canal and St. Mark's Square.4.Amalfi Coast: Renowned for dramatic cliffs, Positano's colorful houses, and coastal views; 5.Milan: Italy's fashion and economic hub, featuring the iconic Milan Cathedral and Leonardo da Vinci's The Last Supper",
                         "Scenic and Cultural Highlights: 1.Cinque Terre: Five charming, colorful fishing villages on the Ligurian coast, perfect for hiking. 2.Tuscany's Countryside: Famous for rolling hills, vineyards, and medieval towns. 3.Pompeii & Naples: Archaeological ruins near the vibrant city of Naples. 4.Sardinia & Capri: Islands known for luxurious, crystal-clear waters, and breathtaking, rugged landscapes. 5.The Dolomites: A mountain paradise in the north for hiking and nature lovers."],
            "context_set" : ""
        },
        {
            "tag": "country_france",
            "patterns": ["I like to explore France", "france", "tell me about France", "I am excited to explore in France", "I will want to visit France", "places in France", "What are the beautiful spot in France?", "What are the famous places in France?",  "tourism in france", "france travel guide", "i want to know about france"],
            "response": ["The Best spot to visit France: 1.Paris: The ultimate destination for art, culture, and romance, featuring the Eiffel Tower, Louvre Museum, and Notre-Dame. 2.French Riviera (Côte d'Azur): Known for beaches and glamour, with cities like Nice, Cannes, and Monaco. 3.Mont Saint-Michel & Normandy: A breathtaking island abbey and historic D-Day landing beaches 4.Loire Valley: Known as the Garden of France,famous for its stunning châteaux (castles). 5.Alsace: A charming region with half-timbered houses and vineyards, particularly in Strasbourg. 6.Lyon: Recognized as the culinary heart of France. "],
            "context_set": ""
        },
        {
            "tag": "country_iceland",
            "patterns": ["I like to explore Iceland", "iceland", "tell me about Iceland", "I am excited to explore in Iceland", "I will want to visit Iceland", "places in Iceland", "What are the beautiful spot in Iceland?", "What are the famous places in Iceland?"],
            "response": ["The Best spot to visit Iceland: 1.Golden Circle: A must-see route featuring Thingvellir National Park, Gullfoss waterfall, and the Geysir geothermal area. 2.Jökulsárlón Glacier Lagoon & Diamond Beach: A breathtaking lagoon filled with icebergs that float out to a black sand beach. 3.Vatnajökull National Park: Home to Europe's largest glacier, offering hiking, ice caves, and diverse volcanic landscapes. 4.South Coast Waterfalls: Skógafoss and the hidden Gljufrabui are highly recommended, accessible waterfalls. 5.Myvatn & North Iceland: Known for geothermal activity, including the Krafla volcano and Húsavík whale watching. 6.Reykjavík: The capital city, famous for the Hallgrímskirkja church and vibrant culture"],
            "context_set": ""
        },
        {
            "tag": "country_china",
            "patterns": ["I like to explore China", "china", "tell me about China", "I am excited to explore in China", "I will want to visit China", "places in China", "What are the beautiful spot in China?", "What are the famous places in China?"],
            "response": ["The Best spot to visit; 1.Beijing: The capital city, home to the Great Wall (especially the Mutianyu section), the Forbidden City, and the Temple of Heaven. 2.Shanghai: A bustling, modern city featuring The Bund, Oriental Pearl Tower, and the Yuyuan Garden. 3.Hong Kong: Renowned for Victoria Peak and its vibrant, urban atmosphere. 4.Zhangjiajie: Known for its otherworldly, towering sandstone pillars, often called the Avatar mountains. 5.Chengdu: Known for its relaxed atmosphere and the Giant Panda Breeding Research Base"],
            "context_set": ""
        },
        {
            "tag": "country_scotland",
            "patterns": ["I like to explore Scotland", "scotland", "tell me about Scotland", "I am excited to explore in Scotland", "I will want to visit Scotland", "places in Scotland", "What are the beautiful spot in Scotland?", "What are the famous places in Scotland?"],
            "response": ["Top Iconic City: 1.Edinburgh: The capital city is famous for its medieval Old Town, neoclassical New Town, and the iconic Edinburgh Castle. 2.Isle of Skye: Renowned for rugged landscapes, the Fairy Pools, and the dramatic Old Man of Storr. 3.Glencoe Valley: A must-see in the Highlands, featuring steep mountains and deep, dramatic valleys. 4.Fort William & Ben Nevis: Known as the Outdoor Capital of the UK perfect for climbing Britain’s highest mountain. 5.Cairngorms National Park: Scotland’s largest national park, perfect for wildlife spotting and hiking. 6.St. Andrews: Known as the home of golf, featuring historic university buildings and stunning coastal scenery."],
            "context_set": ""
        },
        {
            "tag": "country_ireland",
            "patterns": ["I like to explore Ireland", "ireland", "tell me about Ireland", "I am excited to explore in Ireland", "I will want to visit Ireland", "places in Ireland", "What are the beautiful spot in Ireland?", "What are the famous places in Ireland?"],
            "response": ["Top Iconic Place to visit in Ireland: 1.Killarney & Ring of Kerry (Co. Kerry): Famous for lakes, mountains, and driving routes like the Ring of Kerry. 2.Galway City & Cliffs of Moher: Known for its lively Latin Quarter, traditional music, and dramatic, towering sea cliffs. 3.Dublin: The capital offers historic sites like Trinity College (Book of Kells) and the Guinness Storehouse. 4.Cork & Blarney Castle: Known for the English Market and kissing the famous Blarney Stone. 5.Skellig Michael (Co. Kerry): A UNESCO World Heritage site with ancient beehive huts, popular with Star Wars fans. 6.Donegal: Features dramatic scenery, including the Slieve League cliffs."],
            "context_set": ""
        },
        {
            "tag": "country_luxembourg",
            "patterns" : ["I like to explore Luxembourg", "luxembourg", "tell me about Luxembourg", "I am excited to explore in Luxembourg", "I will want to visit Luxembourg", "places in Luxembourg", "What are the beautiful spot in Luxembourg?", "What are the famous places in Luxembourg?"],
            "response": ["Best spot to visit Luxembourg: 1.Luxembourg City (Old Town): The historic core is compact, walkable, and includes the Place d'Armes and Place Guillaume II for dining and atmosphere. 2.Chemin de la Corniche & Bock Casemates: Offering dramatic, panoramic views of the Alzette river valley and ancient underground defenses. 3.Vianden Castle: A beautifully restored medieval castle located in the north of the country. 4.National Museum of History and Art (MNHA): Located in the city center for culture enthusiasts. 5.Upper Sûre Natural Park: Known for its lake and nature trails. 6.Pfaffenthal Panoramic Elevator: Offers stunning, free views of the city."],
            "context_set": ""
        },
        {
            "tag": "country_portugal",
            "patterns": ["I like to explore Portugal", "portugal", "tell me about Portugal", "I am excited to explore in Portugal", "I will want to visit Portugal", "places in Portugal", "What are the beautiful spot in Portugal?", "What are the famous places in Portugal?", "tourism in portugal", "portugal travel guide", "i want to know about portugal"],
            "response": ["Best spot to visit Portugal: 1.Lisbon: The capital city known for its historic neighborhoods (Alfama), iconic landmarks like Belém Tower and Jerónimos Monastery, and vibrant nightlife. 2.Porto: Famous for its riverside Ribeira district, historic port wine cellars, and azulejo tile-covered churches. 3.Sintra: A UNESCO World Heritage site known for its romantic, colorful castles and palaces, including the hilltop Pena Palace and the mysterious Quinta da Regaleira. 4.Algarve: The southern coast featuring stunning, dramatic cliffs and golden beaches, such as Praia da Marinha, as well as charming fishing villages. 5.Coimbra: A historic university city with a rich cultural heritage, often considered one of the country's medieval capitals. 6.Douro Valley: The world's oldest wine region, offering scenic, terraced vineyards along the river, perfect for boat tours and wine tasting. 7.Óbidos: A charming, picturesque medieval town surrounded by walls."],
            "context_set": ""
        },
        {
            "tag": "country_denmark",
            "patterns": ["I like to explore Denmark", "denmark", "tell me about Denmark", "I am excited to explore in Denmark", "I will want to visit Denmark", "places in Denmark", "What are the beautiful spot in Denmark?", "What are the famous places in Denmark?"],
            "response": ["Best spot to visit Denmark: 1.Copenhagen: The capital and must-see destination, featuring the Little Mermaid statue and vibrant culture. 2.Aarhus: Denmark’s second-largest city, known for having fewer crowds and rich cultural attractions. 3.Legoland (Billund): A top-rated attraction, especially for families. 4.Odense: The charming birthplace of Hans Christian Andersen. 5.The North of Denmark: Known for its unique, expansive nature, including 'Cold Hawaii' and the 'Buried Church'. "],
            "context_set": ""
        },
        {
            "tag": "country_spain",
            "patterns": ["I like to explore Spain", "spain", "tell me about Spain", "I am excited to explore in Spain", "I will want to visit Spain", "places in Spain", "What are the beautiful spot in Spain?", "What are the famous places in Spain?"],
            "response": ["Best spot to visit Spain: 1.Barcelona: Famous for Gaudí’s Sagrada Família, Park Güell, and the Gothic Quarter. 2.Madrid: Known for the Royal Palace, Prado Museum, and lively nightlife. 3.Seville: Renowned for the Alcázar Palace, flamenco dancing, and the Plaza de España. 4.Granada: Home to the stunning Alhambra palace and the historic Albayzín neighborhood. 5.Valencia: Known for the futuristic City of Arts and Sciences. 6.San Sebastián: Famed for its culinary scene and La Concha beach."],
            "context_set": ""
        },
        {
            "tag": "country_finland",
            "patterns": ["I like to explore Finland", "finland", "tell me about Finland", "I am excited to explore in Finland", "I will want to visit Finland", "places in Finland", "What are the beautiful spot in Finland?", "What are the famous places in Finland?"],
            "response": ["Best spot to visit finland Best in Winter 1.Rovaniemi (Lapland): The official hometown of Santa Claus, offering Arctic experiences, reindeer rides, and Northern Lights. 2.Levi & Saariselkä: Premier ski resorts in Lapland for snowboarding, skiing, and glass igloo stays. 3.Kemi: Famous for its massive SnowCastle and icebreaker cruises. ",
                         "Best to visit in Summer 1.Helsinki: The capital city, featuring the Temppeliaukio Church, Market Square, and Suomenlinna fortress. 2.Savonlinna: Located in the heart of the Finnish Lakeland, famous for Olavinlinna Castle and opera festivals. 3.Porvoo: A charming, historic town with red riverside wooden houses. 4.Turku & The Archipelago: Finland's oldest city, serving as a gateway to the stunning Archipelago Trail "],
            "context_set": ""
        },
        {
            "tag": "country_brazil",
            "patterns": ["I like to explore Brazil", "brazil", "tell me about Brazil", "I am excited to explore in Brazil", "I will want to visit Brazil", "places in Brazil", "What are the beautiful spot in Brazil?", "What are the famous places in Brazil?"],
            "response": ["Top Iconic cities & Attractions in Brazil 1.Rio de Janeiro: Famous for Christ the Redeemer, Sugarloaf Mountain, and Copacabana/Ipanema beaches. 2.Salvador: Known for its Afro-Brazilian culture, historic Pelourinho district, and vibrant Carnival. 3.São Paulo: Brazil's financial hub, known for top-tier museums, gastronomy, and nightlife. 4.Brasília: A UNESCO city famous for its unique modernist architecture designed by Oscar Niemeyer.",
                         "Natural Wonders & Wildlife 1.Iguaçu Falls: One of the world's largest waterfall systems, located on the border with Argentina. 2.The Amazon Rainforest: Accessible via Manaus, offering jungle trekking, river cruises, and biodiversity tours. 3.Pantanal: The world's largest tropical wetland, unparalleled for wildlife spotting (jaguars, birds, caimans). 4.Lençóis Maranhenses National Park: Famous for its vast, white sand dunes and seasonal rain-filled, emerald-colored lagoons.",
                         "Beaches & coastal Escapes: 1.Fernando de Noronha: A UNESCO-listed archipelago known for pristine, protected beaches and marine life. 2.Florianópolis: A popular southern island city with a mix of stunning beaches (like Joaquina) and modern city life. 3.Paraty: A charming colonial town on the Costa Verde  known for cobblestone streets and nearby beaches"],
            "context_set" : ""
        },
        {
            "tag": "country_argentina",
            "patterns": ["I like to explore Argentina", "argentina", "tell me about Argentina", "I am excited to explore in Argentina", "I will want to visit Argentina", "places in Argentina", "What are the beautiful spot in Argentina?", "What are the famous places in Argentina?"],
            "response": ["Top Destinations to visit in Argentina 1.Iguazu Falls (Misiones): A UNESCO World Heritage site and one of the world's most powerful waterfall systems, boasting 275+ drops, including the massive 'Devil's Throat'. 2.Buenos Aires: The capital city known for its European-style architecture, tango dancing, vibrant nightlife, and historic neighborhoods like Recoleta and San Telmo. 3.El Calafate & Perito Moreno Glacier: The gateway to Los Glaciares National Park, where visitors can witness the stunning Perito Moreno Glacier, one of the few advancing glaciers in the world. 3.Mendoza: The heart of Argentina's wine country, famous for Malbec wines, located at the base of the Andes Mountains. 4.Ushuaia (Tierra del Fuego): Known as the 'End of the World' it is the southernmost city on Earth, acting as a gateway to Antarctica and the rugged Tierra del Fuego National Park. 4.Bariloche & The Lake District: A scenic region perfect for hiking, skiing, and chocolate, surrounded by pristine lakes and Andean peaks. 5.Península Valdés: A top wildlife destination on the Patagonian coast for spotting whales, sea lions, and penguins. "],
            "context_set" : ""
        },
        {
            "tag": "country_egypt",
            "patterns": ["I like to explore Egypt", "egypt", "tell me about Egypt", "I am excited to explore in Egypt", "I will want to visit Egypt", "places in Egypt", "What are the beautiful spot in Egypt?", "What are the famous places in Egypt?"],
            "response": ["Historical place to visit in egypt 1.Cairo & Giza: Home to the Great Pyramids of Giza, the Sphinx, and the Egyptian Museum (including the new Grand Egyptian Museum). 2.Luxor: Known as the world's largest open-air museum, featuring the Valley of the Kings, Karnak Temple, and Hatshepsut Temple. 3.Alexandria: A Mediterranean city with a blend of history and beaches, featuring the Library of Alexandria and Qaitbay Citadel.",
                         "Best Beach & Adventure Destinations 1.Hurghada: A popular Red Sea resort known for crystal-clear waters, scuba diving, and water sports. 2.Sharm El Sheikh: A premier diving and resort city on the Sinai Peninsula, famous for Ras Mohammed National Park. 3.White Desert National Park: A unique, otherworldly landscape featuring surreal chalk rock formations in the western desert. "],
            "context_set": ""
        },
        {
            "tag": "country_southafrica",
            "patterns": ["I like to explore South Africa", "south africa", "tell me about South Africa", "I am excited to explore in South Africa", "I will want to visit South Africa", "places in South Africa", "What are the beautiful spot in South Africa?", "What are the famous places in South Africa?", "tourism in south africa", "south africa travel guide", "i want to know about south africa"],
            "response" : ["Top cities & coastal Destinations 1.Cape Town: Known for Table Mountain, the V&A Waterfront, and historic sites like Robben Island. 2.Knysna & the Garden Route: Famous for its tranquil lagoons, forests, and scenic beaches. 3.Durban: A warm, coastal city known for the 'Golden Mile' beachfront and Zulu culture.",
                          "Scenic & Cultural Experience 1.Cape Winelands (Stellenbosch/Franschhoek): Offers world-class wine tasting, historic Cape Dutch architecture, and gourmet dining. 2.Johannesburg: A vibrant city rich in history, featuring the Apartheid Museum and the Soweto township. 3.Blyde River Canyon: The world's largest 'green' canyon, featuring stunning views of the Three Rondavels."],
            "context_set" : ""
        },
        {
            "tag": "country_vietnam",
            "patterns": ["I like to explore Vietnam", "vietnam", "tell me about Vietnam", "I am excited to explore in Vientam", "I will want to visit Vientam", "places in Vientam", "What are the beautiful spot in Vientam?", "What are the famous places in Vietnam?"],
            "response": ["Best places to visit Vietnam 1.Hanoi: The capital city is known for its 1,000-year-old Old Quarter, street food, and French colonial architecture. 2.Ha Giang Loop: A must-do for motorbike enthusiasts offering breathtaking mountain scenery and, authentic villages. 3.Sapa: Famous for its misty, terraced rice fields, hiking, and indigenous cultures in the northern mountains. 4.Phong Nha-Ke Bang National Park: An adventurer’s paradise with the world's largest caves, including Son Doong and Paradise Cave. 5.Da Nang: A coastal city with clean beaches, the Marble Mountains, and the famous Golden Bridge in Ba Na Hills. 6.Ho Chi Minh City (Saigon): The bustling economic hub known for the War Remnants Museum, French colonial landmarks, and the nearby Cu Chi Tunnels."],
            "context_set": ""
        },
        {
            "tag": "country_mexico",
            "patterns": ["I like to explore Mexico", "mexico", "tell me about Mexico", "I am excited to explore in Mexico", "I will want to visit Mexico", "places in Mexico", "What are the beautiful spot in Mexico?", "What are the famous places in Mexico?"],
            "response": ["Best Coastal Destinations in Mexico 1.Cancun & Riviera Maya: Known for white sand beaches, all-inclusive resorts, and cenotes. 2.Puerto Vallarta: A lively Pacific coast spot with beaches, nightlife, and a scenic boardwalk. 3.Los Cabos: Famous for the iconic Arch rock formation, fishing, and luxury resorts.",
                         "Best Cultural and Historical Cities 1.Mexico City: Offers world-class museums, including the National Museum of Anthropology. 2.San Miguel de Allende: Known for its vibrant arts scene and colonial architecture. 3.Guanajuato: A UNESCO World Heritage site known for its colorful buildings and tunnels."],
            "context_set": ""
        },
        {
            "tag": "country_malaysia",
            "patterns": ["I like to explre Malaysia", "malaysia", "tell me about Malaysia", "I am excited to explore in Malaysia", "I will want to visit Malaysia", "places in Malaysia", "What are the beautiful spot in Malaysia?", "What are the famous places in Malaysia?"],
            "response": ["Best places to visit Malaysia 1.Kuala Lumpur: Petronas Twin Towers, Batu Caves, KL Tower, and shopping in Bukit Bintang. 2.Penang (George Town): UNESCO heritage sites, street art, and famous hawker food. 3.Langkawi: Langkawi Sky Bridge, cable car, duty-free shopping, and beaches like Pantai Cenang. 4.Cameron Highlands: Tea estates (Boh Tea Centre), strawberry farms, and the Mossy Forest. 5.Borneo (Sabah/Sarawak): Sepilok Orangutan Rehabilitation Centre, Mount Kinabalu, and Mulu Caves. 6.Malacca (Melaka): Historical sites, Dutch Square, and Jonker Street night market."],
            "context_set": ""
        },
        {
            "tag": "country_poland",
            "patterns": ["I like to explre Poland", "poland", "tell me about Poland", "I am excited to explore in Poland", "I will want to visit Poland", "places in Poland", "What are the beautiful spot in Poland?", "What are the famous places in Poland?"],
            "response": ["Best cities to visit in Poland 1.Krakow: The cultural capital with a stunning Old Town, Wawel Royal Castle, and the historic Jewish quarter of Kazimierz. Nearby, the poignant Auschwitz-Birkenau Museum and the unique Wieliczka Salt Mine are essential visits. 2.Warsaw: The capital, featuring a reconstructed Old Town, the Royal Route, and the POLIN Museum of the History of Polish Jews. 3.Gdansk: A beautiful Baltic port city known for its colorful, rebuilt architecture, the Neptune Fountain, and the European Solidarity Centre.",
                         "Nature and Scenic Spots 1.Zakopane & Tatra Mountains: Located in the south, this is the premier destination for hiking in the summer and skiing in the winter. 2.Białowieża National Park: A UNESCO World Heritage site, home to the last remaining European bison. 3.Masurian Lake District: Known as the 'Land of a Thousand Lakes,' perfect for sailing and nature enthusiasts."],
            "context_set": ""
        },
        {
            "tag": "country_austria",
            "patterns": ["I like to explre Austria", "austria", "tell me about Austria", "I am excited to explore in Austria", "I will want to visit Austria", "places in Austria", "What are the beautiful spot in Austria?", "What are the famous places in Austria?"],
            "response": ["Best places to vist Austria 1.Vienna: The capital, famous for the Hofburg and Schönbrunn palaces, St. Stephen's Cathedral, and its vibrant coffee house culture. 2.Hallstatt: A world-renowned, picturesque village nestled between mountains and a lake in the Salzkammergut region. 3.Salzburg: Birthplace of Mozart and setting for 'The Sound of Music' featuring the Hohensalzburg Fortress and Mirabell Gardens., 4.Graz: Known for its Mediterranean-style Old Town and Schlossberg.",
                         "Natural and Cultural Landmarks in Austria 1.Schönbrunn Palace (Vienna): The former Habsburg summer residence and top attraction. 2.Wachau Valley: A region famous for wine, scenic Danube boat trips, and the town of Krems. 3.Lake Constance (Bodensee): A lake shared with Germany and Switzerland, ideal for lakeside strolls in Bregenz.  4.Dachstein Glacier: Features a 'stairway to nothingness' and year-round skiing."],
            "context_set": ""
        }
    ]
}

nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')

stem = WordNetLemmatizer()

#preprocess
for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        stop_word = set(stopwords.words('english'))
        token = word_tokenize(pattern)
        lowercase_term = [w.lower() for w in token]
        filtered_token = [word for word in token if word not in string.punctuation]
        #filter_sent = [word1 for word1 in token if word1.lower() not in stop_word]
        lematize_word = [stem.lemmatize(s) for s in token]
        
#Vocabulary set
all_words = []
tags = []
xy = []

for intent in intents["intents"]:
    tag = intent["tag"]
    tags.append(tag)

    for pattern in intent["patterns"]:
        token = word_tokenize(pattern)
        all_words.extend(token)
        xy.append((token,tag))

#remove punctuation
ignore_words = ["?", "!", ".", ","]
all_words = [w.lower() for w in all_words if w not in ignore_words]

#remove duplicates and sort
all_words = sorted(set(all_words))
tags = sorted(set(tags))

#bag of words
def bag_of_words(tokenized_sentence, words):
    tokenized_sentence = [w.lower() for w in tokenized_sentence]
    bag = np.zeros(len(words), dtype = np.float32)

    for idx, word in enumerate(words):
        if word in tokenized_sentence:
            bag[idx] = 1.0

    return bag

all_tags = []

for intent in intents["intents"]:
    all_tags.append(intent["tag"])

tags = sorted(set(all_tags))

X = []
y = []

for(pattern_sentence, tag) in xy:
    bag = bag_of_words(pattern_sentence,all_words)
    X.append(bag)

    label = tags.index(tag)
    y.append(label)

#encoder = OneHotEncoder()
#y = np.array(y).reshape(-1,1)
#y_encode = encoder.fit_transform(y).toarray()

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)

#Neural Network Traning dataset
class NeuralNetwork(nn.Module):
    def __init__(self, input_units, hidden_units, output_units):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_units, hidden_units)
        self.relu1 = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(hidden_units)
        self.dropout1 = nn.Dropout(0.2)

        self.fc2 = nn.Linear(hidden_units, hidden_units)
        self.relu2 = nn.ReLU()
        self.bn2 = nn.BatchNorm1d(hidden_units)
        self.dropout2 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(hidden_units, output_units)
       # self.entropy = nn.CrossEntropyLoss(dim=1)

    def forward(self,x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.bn1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.bn2(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        #output = self.entropy(x)
        return x
    
    #def forward(self,x):
       # x = torch.relu(self.fc1(x))
       # x = torch.relu(self.fc2(x))
       # x = self.fc3(x)
       # return self.entropy(x)

input_size = len(all_words)
hidden_size = 64
output_size = len(tags)

X_train = np.array(X_train)
X_test = np.array(X_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

model = NeuralNetwork(input_size, hidden_size, output_size)
loss = nn.CrossEntropyLoss()
optimer = optim.Adam(model.parameters(), lr = 0.001)

epochs = 300

for epoch in range(epochs):
    optimer.zero_grad()
    y_pred = model(X_train)
    loss_fn = loss(y_pred, y_train)
    loss_fn.backward()
    optimer.step()

    if (epoch+1) % 50 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss_fn.item():.4f}")

model.eval()
accuracy = 0

#Test the model
with torch.no_grad():
    y_pred = model(X_test)
    _,predicted = torch.max(y_pred, 1)
    accuracy = (predicted == y_test).sum().item()/len(y_test)

print("Accuracy: ", accuracy)

#preprocessing function
stemmer = PorterStemmer()

def tokenize(sentence):
    return nltk.word_tokenize(sentence)

def stem(word):
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, all_words):
    tokenized_sentence = [stem(w) for w in tokenized_sentence]
    bag = np.zeros(len(all_words), dtype=np.float32)

    for idx, word in enumerate(all_words):
        if word in tokenized_sentence:
            bag[idx] = 1.0

    return bag

# create prediction 
def predict(sentence):
    token = tokenize(sentence)
    X = bag_of_words(token, all_words)
    X = torch.from_numpy(X).float().unsqueeze(0)

    model.eval()

    with torch.no_grad():
        output = model(X)
        _,predicted = torch.max(output, dim=1)
        predicted_tag = tags[predicted.item()]

        probs = torch.softmax(output,dim=1)
        confidence = probs[0][predicted.item()]

    return predicted_tag, confidence.item()

# Use it
tag, confidence = predict("Hello")

print("Predicted tag: ", tag)
print("Confidence: ", confidence)

#Add confidence
def get_response(sentence):
    tag, confidence = predict(sentence)

    if confidence > 0.2:
        for intent in intents['intents']:
            if intent['tag'] == tag:
                return random.choice(intent['response'])
    
    else:
        return "I don't understand..."

#chatbot loop   
while True:
    sentence = input("User: ")
    if sentence.lower() in ["quit", "thankyou", "goodbye", "see you later"]:
        print("Bot: Goodbye!")
        break

    response = get_response(sentence)
    print("Bot: ", response)

data = {
    "model_state": model.state_dict(),
    "tags": tags,
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "all_words": all_words,
}

torch.save({
    "model_state": model.state_dict(),
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "all_words": all_words,
    "tags": tags
}, "chatbot_model.pth")