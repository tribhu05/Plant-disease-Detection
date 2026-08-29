"""
CropGuard Knowledge Base
Agronomic data, disease characteristics, treatments, and management strategies
for 22 multi-crop health classes across Cashew, Cassava, Maize, and Tomato.
"""

DISEASE_DATABASE = {
    "Cashew anthracnose": {
        "crop": "Cashew",
        "condition": "Anthracnose",
        "type": "Fungal",
        "pathogen": "Colletotrichum gloeosporioides",
        "symptoms": "Dark reddish-brown angular necrotic lesions on young leaves, twigs, and inflorescences. Leaves dry up, curl, and drop prematurely. Sunken resinous lesions on nuts and apples.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.40},
        "immediate_action": "Prune infected twigs, young shoots, and mummified fruits. Destroy and burn diseased crop debris immediately to reduce spore spread.",
        "organic_remedies": "Apply neem oil extract spray (3-5 ml/L) or copper oxychloride formulations. Spray Trichoderma viride bio-fungicide during early flowering.",
        "chemical_treatment": "Apply Mancozeb (2.5 g/L) or Carbendazim (1 g/L) or Azoxystrobin + Difenoconazole at vegetative flushing and flower emergence at 14-day intervals.",
        "prevention": "Ensure adequate tree spacing and pruning for canopy ventilation. Avoid sprinkler irrigation wetting leaves. Apply balanced N-P-K fertilizer with micronutrients (Zinc, Boron)."
    },
    "Cashew gumosis": {
        "crop": "Cashew",
        "condition": "Gummosis (Stem / Twig Exudation)",
        "type": "Fungal / Physiological",
        "pathogen": "Lasiodiplodia theobromae / Phytophthora spp.",
        "symptoms": "Amber-colored gum exudation from bark fissures on trunk and main branches. Bark cracking, wood discoloration, branch dieback, and yellowing of canopy.",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.35},
        "immediate_action": "Scrape diseased bark tissue down to healthy wood using a sanitized chisel, and disinfect with 10% sodium hypochlorite solution.",
        "organic_remedies": "Paste the scraped trunk area with Bordeaux paste (1:1:10) or lime sulfur wash mixed with neem cake extract.",
        "chemical_treatment": "Drench trunk and collar with Metalaxyl-Mancozeb (2 g/L) or apply Copper Oxychloride paint (50 g in 1 L linseed oil/water).",
        "prevention": "Avoid trunk injuries from weeding equipment. Improve soil drainage around tree base. Paint trunks annually with protective white lime-copper wash."
    },
    "Cashew healthy": {
        "crop": "Cashew",
        "condition": "Healthy Foliage",
        "type": "Healthy",
        "pathogen": "None (Optimum Plant Health)",
        "symptoms": "Vibrant green, glossy foliage with intact leaf margins. Strong flush growth, well-developed panicles, and no signs of lesion, spotting, or insect damage.",
        "severity_thresholds": {"mild": 0.0, "moderate": 0.0},
        "immediate_action": "No treatment required. Maintain scheduled routine maintenance and periodic monitoring.",
        "organic_remedies": "Apply composted organic manure and vermicompost around tree drip lines during pre-monsoon season.",
        "chemical_treatment": "None required. Maintain standard recommended NPK fertilization schedules.",
        "prevention": "Regular weeding, mulching, drip irrigation during dry spells, and routine scouting for early pest emergence."
    },
    "Cashew leaf miner": {
        "crop": "Cashew",
        "condition": "Leaf Miner Infestation",
        "type": "Insect Pest",
        "pathogen": "Acrocercops syngramma (Larval tunneling)",
        "symptoms": "Silvery or translucent serpentine mines/tunnels on young tender leaves. Mined areas turn brown, blistered, dry, and tear easily, leading to stunted leaf development.",
        "severity_thresholds": {"mild": 0.10, "moderate": 0.30},
        "immediate_action": "Manually crush visible larvae within blisters on young seedlings. Collect and destroy heavily mined shed leaves.",
        "organic_remedies": "Foliar spray of 5% Neem Seed Kernel Extract (NSKE) or Pongamia oil (3 ml/L) during flush emergence. Release parasitic wasps (Braconids).",
        "chemical_treatment": "Spray Lambdacyhalothrin (0.6 ml/L) or Profenofos 50 EC (1.5 ml/L) or Spinosad (0.3 ml/L) at the emergence of new tender flushes.",
        "prevention": "Time pruning to synchronize flush production. Monitor young vegetative flushes weekly. Avoid excessive nitrogenous fertilizers that promote soft foliage."
    },
    "Cashew red rust": {
        "crop": "Cashew",
        "condition": "Red Rust (Algal Leaf Spot)",
        "type": "Algal Pathogen",
        "pathogen": "Cephaleuros virescens",
        "symptoms": "Circular reddish-orange, velvety or raised rust-like spots on upper leaf surfaces. Over time, spots turn dark brown and cause localized leaf tissue necrosis.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.38},
        "immediate_action": "Prune densely shaded branches to allow sunlight penetration. Remove severely encrusted lower foliage.",
        "organic_remedies": "Spray Bordeaux mixture 1% or copper hydroxide at first appearance of orange velvet colonies.",
        "chemical_treatment": "Foliar application of Copper Oxychloride (3 g/L) or Copper Hydroxide (2.5 g/L). Repeat after 15 days if humid conditions persist.",
        "prevention": "Improve orchard air circulation and drainage. Maintain tree vigor with balanced nutrients (potash and micronutrients) to enhance leaf cuticle thickness."
    },
    "Cassava bacterial blight": {
        "crop": "Cassava",
        "condition": "Bacterial Blight (CBB)",
        "type": "Bacterial",
        "pathogen": "Xanthomonas axonopodis pv. manihotis",
        "symptoms": "Angular water-soaked spots along leaf veins, expanding into necrotic brown patches with yellow halos. Severe gum exudation on petiole/stems, wilt, and top dieback.",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.35},
        "immediate_action": "Rogue and incinerate infected plants immediately. Disinfect cutting knives and harvesting tools between plants.",
        "organic_remedies": "Apply bio-control agents such as Bacillus subtilis and Pseudomonas fluorescens root dip and foliar drench.",
        "chemical_treatment": "Foliar spray with Streptocycline (100-150 ppm) combined with Copper Oxychloride (2 g/L) during early vegetative stages.",
        "prevention": "Use certified disease-free stem cuttings from resistant cassava varieties. Practice crop rotation with non-host crops (maize, legumes). Avoid movement in wet fields."
    },
    "Cassava brown spot": {
        "crop": "Cassava",
        "condition": "Brown Leaf Spot",
        "type": "Fungal",
        "pathogen": "Passalora henningsii (Cercospora henningsii)",
        "symptoms": "Uniform circular to angular brown spots (3-12 mm) with distinct dark borders and yellowish margins. Older lower leaves turn yellow, senesce, and drop early.",
        "severity_thresholds": {"mild": 0.18, "moderate": 0.42},
        "immediate_action": "Remove and compost or bury fallen infected leaves to reduce secondary inocula in the field.",
        "organic_remedies": "Spray plant extracts of garlic, neem, or bio-fungicide Trichoderma harzianum at first lesion sighting.",
        "chemical_treatment": "Spray Mancozeb (2 g/L), Chlorothalonil (2 g/L), or Azoxystrobin (1 ml/L) if high defoliation threatens tuber yield during rainy seasons.",
        "prevention": "Plant resistant cultivars. Space plants appropriately (1m x 1m) to minimize canopy humidity. Maintain balanced potassium levels to boost defense."
    },
    "Cassava green mite": {
        "crop": "Cassava",
        "condition": "Green Mite Damage (CGM)",
        "type": "Arachnid Pest",
        "pathogen": "Mononychellus tanajoa",
        "symptoms": "Yellow pinprick speckling (chlorotic mottling) on young terminal leaves. Stunted, distorted 'candle-stick' shoot tips with severe leaf drop and reduced canopy.",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.35},
        "immediate_action": "Inspect shoot tips regularly. Prune and bag heavily infested top shoots during early localized infestation.",
        "organic_remedies": "Conserve or release predatory mites (Typhlodromalus aripo). Apply insecticidal soap spray or neem seed extract (5%).",
        "chemical_treatment": "Apply selective acaricides such as Spiromesifen (0.8 ml/L), Fenpyroximate (1 ml/L), or Abamectin (0.5 ml/L) targeting shoot tips.",
        "prevention": "Intercrop cassava with maize or pigeon pea to disrupt pest buildup. Plant early in rainy season so crops develop full canopy before dry mite season."
    },
    "Cassava healthy": {
        "crop": "Cassava",
        "condition": "Healthy Plant",
        "type": "Healthy",
        "pathogen": "None (Optimum Plant Health)",
        "symptoms": "Deep green palmate leaves with sturdy petioles. Vigorous apex growth, thick stems, and absence of mottling, warping, or leaf spots.",
        "severity_thresholds": {"mild": 0.0, "moderate": 0.0},
        "immediate_action": "No intervention required. Keep up routine agronomic care.",
        "organic_remedies": "Apply organic mulch and compost around root zone to retain soil moisture and microbial diversity.",
        "chemical_treatment": "None needed. Apply standard N:P:K (12:12:17 or 15:15:15) tuber bulking fertilization.",
        "prevention": "Ensure good drainage, weed regularly during first 3 months, and inspect stems for clean seed-stem multiplication."
    },
    "Cassava mosaic": {
        "crop": "Cassava",
        "condition": "Cassava Mosaic Disease (CMD)",
        "type": "Viral",
        "pathogen": "Cassava mosaic geminivirus (Vector: Bemisia tabaci whitefly)",
        "symptoms": "Distinct bright yellow/pale green mosaic patterns on leaves, severe leaf distortion, asymmetry, stunted dwarfed foliage, and drastic tuber yield loss.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.40},
        "immediate_action": "Immediately uproot (rogue) infected plants, transport in bags, and destroy away from the field.",
        "organic_remedies": "Install yellow sticky traps (15-20 per acre) to trap whitefly vectors. Spray neem seed oil or Beauveria bassiana bio-insecticide.",
        "chemical_treatment": "No direct viricide exists. Control whitefly vectors using systemic insecticides: Imidacloprid (0.3 ml/L) or Acetamiprid (0.4 g/L).",
        "prevention": "Use virus-resistant planting stock (e.g., TMS varieties). Never take stem cuttings from symptomatic mother plants. Isolate new fields."
    },
    "Maize fall armyworm": {
        "crop": "Maize",
        "condition": "Fall Armyworm Damage (FAW)",
        "type": "Insect Pest",
        "pathogen": "Spodoptera frugiperda (Larval feeding)",
        "symptoms": "Windowpane leaf feeding damage evolving into large ragged holes and ragged whorl tearing. Characteristic coarse sawdust-like frass accumulated in central whorl.",
        "severity_thresholds": {"mild": 0.10, "moderate": 0.32},
        "immediate_action": "Apply a pinch of dry sand/sawdust mixed with wood ash or neem powder directly into central leaf whorls.",
        "organic_remedies": "Apply Bacillus thuringiensis (Bt) kurstaki (2 g/L) or Metarhizium anisopliae or Spodoptera frugiperda NPV bio-pesticide into the whorl in evening.",
        "chemical_treatment": "Whorl application of Emamectin Benzoate 5 SG (0.4 g/L), Chlorantraniliprole 18.5 SC (0.4 ml/L), or Spinetoram 11.7 SC (0.5 ml/L).",
        "prevention": "Practice push-pull technology (intercrop with Desmodium, border with Napier grass). Early synchronous planting. Regular pheromone trap monitoring."
    },
    "Maize grasshoper": {
        "crop": "Maize",
        "condition": "Grasshopper Foliage Damage",
        "type": "Insect Pest",
        "pathogen": "Hieroglyphus daganensis / Zonocerus variegatus",
        "symptoms": "Irregular jagged chewing along leaf margins, skeletonized foliage, shredded leaves with only midribs remaining during heavy swarming.",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.35},
        "immediate_action": "Clear bunds and field borders where nymph egg pods hatch. Hand-pick and destroy nymphs during cool early mornings.",
        "organic_remedies": "Spray entomopathogenic fungi Metarhizium acridum (Green Muscle) or botanical neem-garlic concentrated extracts.",
        "chemical_treatment": "Foliar barrier spray of Malathion 50 EC (2 ml/L), Chlorpyrifos 20 EC (2.5 ml/L), or Deltamethrin (1 ml/L) along field borders and crop.",
        "prevention": "Deep summer plowing to expose grasshopper egg pods to sunlight and natural bird predators. Keep field perimeters weed-free."
    },
    "Maize healthy": {
        "crop": "Maize",
        "condition": "Healthy Maize",
        "type": "Healthy",
        "pathogen": "None (Optimum Plant Health)",
        "symptoms": "Broad, arching deep green leaves with clean unbroken margins. Strong stalks, vigorous whorl emergence, and well-formed silk and tassels.",
        "severity_thresholds": {"mild": 0.0, "moderate": 0.0},
        "immediate_action": "No treatment required. Maintain scheduled irrigation and weed-free conditions.",
        "organic_remedies": "Side-dress with well-decomposed farmyard manure or vermicompost prior to knee-high and tasseling stages.",
        "chemical_treatment": "None needed. Apply split dose of Nitrogen (Urea) and Potassium according to crop growth calendar.",
        "prevention": "Ensure proper plant population, timely thinning, adequate moisture during pollination, and periodic pest surveillance."
    },
    "Maize leaf beetle": {
        "crop": "Maize",
        "condition": "Corn Leaf Beetle / Flea Beetle",
        "type": "Insect Pest",
        "pathogen": "Chaetocnema pulicaria / Oulema melanopus",
        "symptoms": "Linear narrow feeding grooves (windowing) on upper leaf surfaces between veins. Shot-hole punctures and bronzed dried leaf stripes, vectoring Stewart's wilt.",
        "severity_thresholds": {"mild": 0.10, "moderate": 0.30},
        "immediate_action": "Scout seedling crops twice weekly. Treat if >10% of seedlings show feeding scratches.",
        "organic_remedies": "Dust with diatomaceous earth or spray botanical pyrethrum / pongamia oil formulation (3 ml/L).",
        "chemical_treatment": "Spray Thiamethoxam 25 WG (0.3 g/L), Clothianidin, or Cypermethrin 10 EC (1.5 ml/L) targeting young seedlings.",
        "prevention": "Use systemic insecticide-treated hybrid seeds. Manage grassy weed hosts around field margins before crop emergence."
    },
    "Maize leaf blight": {
        "crop": "Maize",
        "condition": "Northern Corn Leaf Blight (NCLB)",
        "type": "Fungal",
        "pathogen": "Exserohilum turcicum (Setosphaeria turcica)",
        "symptoms": "Long, elliptical, cigar-shaped grayish-green to tan lesions (2.5 - 15 cm long) parallel to leaf veins. Lesions coalesce into extensive dead leaf blighted areas.",
        "severity_thresholds": {"mild": 0.14, "moderate": 0.38},
        "immediate_action": "Remove and bury severely blighted lower leaves if infection starts before tasseling.",
        "organic_remedies": "Apply foliar bio-fungicide Bacillus subtilis or Trichoderma drench during early vegetative stages.",
        "chemical_treatment": "Spray Azoxystrobin + Difenoconazole (1 ml/L), Propiconazole 25 EC (1 ml/L), or Mancozeb 75 WP (2.5 g/L) at first symptom appearance.",
        "prevention": "Plant resistant hybrid corn cultivars. Rotate with non-grass crops (soybeans, cowpeas). Incorporate crop residues deep into soil after harvest."
    },
    "Maize leaf spot": {
        "crop": "Maize",
        "condition": "Gray Leaf Spot (GLS)",
        "type": "Fungal",
        "pathogen": "Cercospora zeae-maydis",
        "symptoms": "Small tan spots maturing into distinct, rectangular blocky lesions restricted by parallel leaf veins. In severe attacks, entire leaf canopy blights and withers.",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.36},
        "immediate_action": "Improve airflow by controlling excessive plant density. Clear infected lower debris.",
        "organic_remedies": "Apply Copper sulfate / Bordeaux mixture or fermented bio-fertilizer formulations with lactic acid bacteria.",
        "chemical_treatment": "Apply Pyraclostrobin + Fluxapyroxad, Azoxystrobin (1 ml/L), or Tebuconazole (1 ml/L) at tasseling or when lesions reach ear leaf.",
        "prevention": "Use resistant maize hybrids. Practice minimum 2-year crop rotation. Avoid continuous zero-till corn on corn in high disease history fields."
    },
    "Maize streak virus": {
        "crop": "Maize",
        "condition": "Maize Streak Disease (MSD)",
        "type": "Viral",
        "pathogen": "Maize streak virus (MSV) (Vector: Cicadulina leafhoppers)",
        "symptoms": "Continuous or interrupted narrow chlorotic (white to pale yellow) streaks running parallel along leaf veins from base to tip. Severe stunting and barren cobs.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.40},
        "immediate_action": "Rogue out early-infected stunted plants within 3-4 weeks after germination.",
        "organic_remedies": "Spray neem oil (5 ml/L) and install yellow/orange sticky cards to monitor and suppress leafhopper vector populations.",
        "chemical_treatment": "Control leafhopper vector by seed treatment with Imidacloprid (6 g/kg seed) or foliar spray of Dimethoate 30 EC (1.7 ml/L) or Dinotefuran.",
        "prevention": "Plant MSV-resistant / tolerant cultivars. Plant early at the onset of rains. Avoid planting downwind from older infected cereal crops."
    },
    "Tomato healthy": {
        "crop": "Tomato",
        "condition": "Healthy Tomato",
        "type": "Healthy",
        "pathogen": "None (Optimum Plant Health)",
        "symptoms": "Lush compound leaves, uniform dark green foliage without spots or curl, vigorous branching, prolific flowering and fruit set.",
        "severity_thresholds": {"mild": 0.0, "moderate": 0.0},
        "immediate_action": "No treatment needed. Continue regular care, staking, and drip fertigation.",
        "organic_remedies": "Apply vermicompost, seaweed extract foliar spray (2 ml/L), and beneficial mycorrhizal root inoculants.",
        "chemical_treatment": "None needed. Maintain balanced N-P-K-Ca-Mg fertigation program.",
        "prevention": "Prune suckers, maintain mulch layer to prevent soil splash, and monitor weekly for early pest/disease ingress."
    },
    "Tomato leaf blight": {
        "crop": "Tomato",
        "condition": "Tomato Blight (Early / Late Blight Complex)",
        "type": "Fungal / Oomycete",
        "pathogen": "Alternaria solani (Early) / Phytophthora infestans (Late)",
        "symptoms": "Concentric dark brown 'target-board' spots with yellow halos (Early Blight) or rapid water-soaked dark greasy patches with white mildew underneath (Late Blight).",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.35},
        "immediate_action": "Prune all infected lower leaves immediately. Avoid touching healthy plants when leaves are wet.",
        "organic_remedies": "Spray copper hydroxide (2 g/L) or bio-control Bacillus amyloliquefaciens / Trichoderma harzianum at 7-day intervals.",
        "chemical_treatment": "For Late Blight: Cymoxanil + Mancozeb (2 g/L), Dimethomorph, or Metalaxyl. For Early Blight: Difenoconazole (0.5 ml/L) or Azoxystrobin.",
        "prevention": "Stake plants for upright growth. Use drip irrigation (never overhead sprinkler). Mulch base with straw to block soil-to-leaf rain splash."
    },
    "Tomato leaf curl": {
        "crop": "Tomato",
        "condition": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "type": "Viral",
        "pathogen": "Tomato yellow leaf curl begomovirus (Vector: Bemisia tabaci whitefly)",
        "symptoms": "Upward curling, puckering, and crumpling of leaf margins. Severe chlorosis (yellowing), reduced leaf size ('shoestringing'), bushy stunted growth, and flower drop.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.38},
        "immediate_action": "Immediately rogue out symptomatic plants in closed plastic bags and burn them.",
        "organic_remedies": "Install 20+ yellow sticky traps per acre. Spray 2% neem oil or Pongamia soap to suffocate whiteflies.",
        "chemical_treatment": "Foliar vector control: Imidacloprid 17.8 SL (0.5 ml/L), Spirotetramat (1 ml/L), or Diafenthiuron 50 WP (1 g/L) alternating modes of action.",
        "prevention": "Grow TYLCV-resistant hybrids. Use 40-50 mesh insect-proof net in seedling nurseries. Barrier crops (maize/sorghum) around tomato fields."
    },
    "Tomato septoria leaf spot": {
        "crop": "Tomato",
        "condition": "Septoria Leaf Spot",
        "type": "Fungal",
        "pathogen": "Septoria lycopersici",
        "symptoms": "Numerous small circular spots (2-4 mm) with dark brown margins and sunken grayish-white centers dotted with tiny black pycnidia. Progressive lower-to-upper defoliation.",
        "severity_thresholds": {"mild": 0.12, "moderate": 0.35},
        "immediate_action": "Prune and dispose of infected bottom leaves touching the ground. Sanitize pruning shears between plants.",
        "organic_remedies": "Spray Copper Octanoate (copper soap) or potassium bicarbonate bio-salts at 7-day intervals during wet weather.",
        "chemical_treatment": "Foliar application of Chlorothalonil 75 WP (2 g/L), Mancozeb 75 WP (2.5 g/L), or Pyraclostrobin + Metiram.",
        "prevention": "Rotate crops with non-solanaceous crops for 3 years. Use thick organic/plastic mulch. Stake and prune for optimal air circulation."
    },
    "Tomato verticulium wilt": {
        "crop": "Tomato",
        "condition": "Verticillium Wilt",
        "type": "Soil-borne Fungal",
        "pathogen": "Verticillium dahliae / Verticillium albo-atrum",
        "symptoms": "V-shaped yellow chlorotic wedges extending from leaf margins between main veins on lower foliage. Vascular discoloration (brown streaks in stem xylem), midday wilting.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.40},
        "immediate_action": "Uproot severely wilted plants along with surrounding root soil ball. Do not compost infected plant debris.",
        "organic_remedies": "Soil solarization with clear plastic for 6-8 weeks during summer. Incorporate bio-agent Trichoderma viride with compost.",
        "chemical_treatment": "No curative chemical exists once vascular system is infected. Soil drenching with Carbendazim (1 g/L) may slow localized progression.",
        "prevention": "Plant resistant (V/VF) certified tomato seed varieties. Implement 4-year crop rotation avoiding potatoes, eggplants, and peppers. Maintain soil pH 6.5-7.0."
    }
}


def get_disease_info(class_name: str) -> dict:
    """Retrieve full disease profile and recommendations for a given class name."""
    if class_name in DISEASE_DATABASE:
        return DISEASE_DATABASE[class_name]
    
    # Fallback parser if name format differs
    for key, data in DISEASE_DATABASE.items():
        if key.lower() == class_name.lower().replace("___", " ").replace("_", " "):
            return data
            
    return {
        "crop": class_name.split()[0] if " " in class_name else "Unknown",
        "condition": class_name,
        "type": "Agricultural Diagnostic",
        "pathogen": "Pathogen assessment in progress",
        "symptoms": "Leaf morphological alteration detected by computer vision model.",
        "severity_thresholds": {"mild": 0.15, "moderate": 0.40},
        "immediate_action": "Isolate affected crops and inspect underside of leaves for pests or fungal spores.",
        "organic_remedies": "Apply neem oil extract spray or bio-fungicide solution.",
        "chemical_treatment": "Consult local agricultural extension officer for approved regional treatments.",
        "prevention": "Maintain clean field sanitation, balanced fertilization, and good crop aeration."
    }


def estimate_severity(class_name: str, cam_mask_ratio: float, avg_intensity: float) -> dict:
    """
    Estimate disease severity (Healthy / Mild / Moderate / Severe)
    based on the class type and Grad-CAM lesion activation metrics.
    """
    info = get_disease_info(class_name)
    if "healthy" in class_name.lower() or info.get("type") == "Healthy":
        return {
            "level": "Healthy",
            "score": 0.0,
            "percentage": "0.0%",
            "color": "#2d6a4f",
            "badge_class": "badge-healthy",
            "description": "Foliage exhibits healthy morphology with no detectable pathological lesions."
        }
    
    # Combined severity index = 60% activation area ratio + 40% peak intensity
    severity_index = (cam_mask_ratio * 0.6) + (avg_intensity * 0.4)
    severity_index = min(max(severity_index, 0.05), 0.98)
    
    if severity_index < 0.28:
        level = "Mild"
        color = "#2a9d8f"
        badge_class = "badge-mild"
        desc = "Early-stage localized infection detected. Immediate organic/cultural control can prevent spread."
    elif severity_index < 0.60:
        level = "Moderate"
        color = "#e76f51"
        badge_class = "badge-moderate"
        desc = "Established disease symptoms across foliage. Recommended targeted treatment required."
    else:
        level = "Severe"
        color = "#d90429"
        badge_class = "badge-severe"
        desc = "Extensive tissue damage / pathogen colonization. Urgent intervention required to salvage crop yield."
        
    return {
        "level": level,
        "score": round(severity_index, 3),
        "percentage": f"{round(severity_index * 100, 1)}%",
        "color": color,
        "badge_class": badge_class,
        "description": desc
    }
