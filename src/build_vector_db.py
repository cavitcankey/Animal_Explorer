import os
import chromadb
from chromadb.utils import embedding_functions

KNOWLEDGE_BASE = {
    "Butterfly": [
        ("Identification", "Butterflies (order Lepidoptera) are diurnal insects characterized by two pairs of large membranous wings covered in microscopic overlapping chitinous scales, club-shaped antennae, and a coiled proboscis.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Butterflies inhabit nearly all terrestrial ecosystems worldwide except Antarctica, reaching highest species diversity in tropical rainforests, meadows, wetlands, and woodland edges.", "National Geographic; IUCN Red List"),
        ("Diet", "Adult butterflies feed primarily on flower nectar, tree sap, rotting fruit, and mineral-rich moisture (puddling), whereas larvae (caterpillars) consume specific host-plant leaves.", "Encyclopedia Britannica; USDA Forest Service"),
        ("Behavior", "Butterflies are ectothermic daytime fliers that bask with wings angled toward sunlight to warm flight muscles; migratory species like the Monarch travel thousands of kilometers seasonally.", "National Geographic; Animal Diversity Web (ADW)"),
        ("Life cycle", "Butterflies undergo complete metamorphosis (holometabolism) across four distinct stages: egg, feeding larva (caterpillar), quiescent pupa (chrysalis), and winged reproductive adult.", "Encyclopedia Britannica; Smithsonian Institution"),
        ("Ecological role", "Butterflies act as important diurnal pollinators for flowering plants, serve as primary consumers and prey in terrestrial food webs, and function as sensitive bioindicators of ecosystem health.", "IUCN Red List; National Geographic")
    ],
    "Cat": [
        ("Identification", "The domestic cat (Felis catus) is a small carnivorous mammal in the family Felidae with a flexible spine, retractable claws, vertical slit pupils, sensitive whiskers, and a tapetum lucidum for low-light vision.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Domesticated in the Near East around 9,000 years ago from the African wildcat (Felis lybica), domestic cats now live globally alongside humans in urban, suburban, and rural environments.", "Smithsonian Institution; IUCN Red List"),
        ("Diet", "Cats are obligate carnivores whose metabolism requires nutrients found naturally only in animal tissue, including taurine, arachidonic acid, and preformed vitamin A.", "National Research Council; Encyclopedia Britannica"),
        ("Behavior", "Cats are crepuscular ambush predators that communicate through vocalizations (meowing, purring, hissing), ear and tail posture, and scent marking via facial and paw glands.", "Animal Diversity Web (ADW); Cornell Feline Health Center"),
        ("Life cycle", "Female cats reach sexual maturity between 5 and 9 months, have an induced ovulation cycle with a 63–65 day gestation period, and typically live 12–18 years indoors.", "Cornell Feline Health Center; Encyclopedia Britannica"),
        ("Ecological role", "In human settlements cats help control commensal rodent populations, though free-ranging feral cats exert significant predation pressure on native songbirds, reptiles, and small mammals.", "IUCN Red List; Nature Communications")
    ],
    "Chicken": [
        ("Identification", "The domestic chicken (Gallus gallus domesticus) is a medium-sized ground-dwelling gallinaceous bird featuring a fleshy red comb and wattles, short curved beak, scaly legs, and tetrachromatic color vision.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Descended primarily from the red junglefowl (Gallus gallus) of Southeast Asian forests and scrublands, chickens are raised worldwide across farms, pastures, and backyard coops.", "FAO; Smithsonian Institution"),
        ("Diet", "Chickens are omnivorous ground-foragers that scratch soil for seeds, grains, insects, worms, and green vegetation, ingesting small grit stones into a muscular gizzard to grind food.", "Encyclopedia Britannica; USDA"),
        ("Behavior", "Chickens are diurnal social birds that form structured dominance hierarchies (pecking orders), take dust baths to maintain plumage, and roost in elevated places at night.", "Animal Diversity Web (ADW); Applied Animal Behaviour Science"),
        ("Life cycle", "Hens lay eggs on an approximately 24–26 hour ovulatory cycle; fertilized eggs incubate for 21 days before precocial chicks hatch, reaching adult maturity in 16–24 weeks.", "Encyclopedia Britannica; FAO"),
        ("Ecological role", "As the world's most numerous domesticated livestock species, chickens provide primary global protein through eggs and meat while contributing to insect control and nutrient cycling in integrated farms.", "FAO; National Geographic")
    ],
    "Cow": [
        ("Identification", "Domestic cattle (Bos taurus and Bos indicus) are large cloven-hoofed herbivorous ungulates in the family Bovidae with a broad muzzle, laterally placed eyes providing ~300-degree vision, and a four-chambered stomach.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Domesticated roughly 10,500 years ago from wild aurochs, cattle inhabit grasslands, pastures, savannas, and agricultural rangelands across every continent except Antarctica.", "FAO; Smithsonian Institution"),
        ("Diet", "Cattle are strict herbivorous ruminants that graze on grasses, clover, hay, and silage, relying on microbial fermentation in the rumen to break down tough plant cellulose.", "Encyclopedia Britannica; USDA"),
        ("Behavior", "Cattle are social herd animals that form stable matriarchal groups, spend 6–8 hours daily grazing and another 6–8 hours ruminating (chewing cud), and communicate via low-frequency vocalizations.", "Animal Diversity Web (ADW); Applied Animal Behaviour Science"),
        ("Life cycle", "Heifers reach breeding maturity around 12–15 months, undergo a 9-month (approximately 283-day) gestation period usually producing a single calf, and can live 15–20 years.", "Encyclopedia Britannica; FAO"),
        ("Ecological role", "Managed grazing cattle shape grassland plant diversity and recycle nutrients through manure, while enteric rumen fermentation makes cattle a major focus of agricultural methane mitigation research.", "FAO; IPCC Agricultural Report")
    ],
    "Dog": [
        ("Identification", "The domestic dog (Canis lupus familiaris) is a carnivoran mammal of the family Canidae possessing up to 300 million olfactory receptors, digitigrade paws with non-retractable claws, and wide breed diversity.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "As the earliest domesticated species descended from the gray wolf, dogs live across virtually every human-inhabited environment worldwide, from dense cities to Arctic and rural regions.", "Smithsonian Institution; National Geographic"),
        ("Diet", "Dogs are facultative carnivores (omnivorous scavengers) that evolved extra copies of the AMY2B amylase gene, enabling digestion of dietary starches alongside animal proteins and fats.", "Nature; Encyclopedia Britannica"),
        ("Behavior", "Dogs are highly social pack-oriented animals with advanced sensitivity to human pointing gestures, gaze cues, and vocal tone, thermoregulating primarily through panting.", "Animal Diversity Web (ADW); Science"),
        ("Life cycle", "Dogs reach sexual maturity between 6 and 18 months depending on body size, have a gestation period of roughly 63 days, and live an average of 10–15 years.", "American Kennel Club; Encyclopedia Britannica"),
        ("Ecological role", "Domestic dogs serve vital working roles in herding, search-and-rescue, assistance, and conservation detection, while free-roaming populations can impact wildlife through predation and disease transmission.", "IUCN Red List; National Geographic")
    ],
    "Elephant": [
        ("Identification", "Elephants (family Elephantidae) are the largest living terrestrial mammals—comprising African savanna, African forest, and Asian species—distinguished by a muscular trunk, elongated ivory tusks, and pillar-like legs.", "Encyclopedia Britannica; IUCN Red List"),
        ("Habitat", "Elephants inhabit sub-Saharan African savannas, woodlands, and tropical rainforests as well as South and Southeast Asian scrub forests, grasslands, and river valleys.", "IUCN Red List; World Wildlife Fund (WWF)"),
        ("Diet", "Elephants are megaherbivores consuming 100–200 kg of grasses, leaves, bark, roots, and fruits daily, using their prehensile trunk and high-crowned molar teeth to strip and grind vegetation.", "National Geographic; Animal Diversity Web (ADW)"),
        ("Behavior", "Elephants live in tightly bonded matriarchal family herds led by the oldest female and communicate over several kilometers using low-frequency infrasound and seismic ground vibrations.", "Animal Diversity Web (ADW); Smithsonian Institution"),
        ("Life cycle", "Elephants have the longest gestation period of any land mammal at approximately 22 months, usually birthing a single calf every 4–5 years and living 60–70 years in the wild.", "Encyclopedia Britannica; IUCN Red List"),
        ("Ecological role", "As keystone ecosystem engineers, elephants disperse large seeds over long distances, open forest canopies, create firebreaks, and excavate dry-season waterholes used by many other species.", "World Wildlife Fund (WWF); National Geographic")
    ],
    "Horse": [
        ("Identification", "The domestic horse (Equus ferus caballus) is an odd-toed ungulate in the family Equidae characterized by single-digit weight-bearing hooves, a long mane and tail, and the largest eyes of any land mammal.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Domesticated on the Eurasian steppes around 5,500 years ago, horses thrive in open grasslands, steppes, meadows, and managed pastures worldwide, with feral populations on several continents.", "Smithsonian Institution; National Geographic"),
        ("Diet", "Horses are continuous grazing herbivores and hindgut fermenters whose enlarged cecum and colon house symbiotic microbes that digest fibrous grasses without a multi-chambered stomach.", "Encyclopedia Britannica; NRC Equine Nutrition"),
        ("Behavior", "Horses are prey-adapted herd animals with nearly 350-degree monocular vision and an anatomical stay apparatus in their legs that lets them lock joints and sleep while standing.", "Animal Diversity Web (ADW); Encyclopedia Britannica"),
        ("Life cycle", "Mares have an approximately 11-month (335–340 day) gestation period, giving birth to a precocial foal capable of standing and running within hours; domestic horses live 25–30 years.", "Encyclopedia Britannica; American Association of Equine Practitioners"),
        ("Ecological role", "In grassland ecosystems, equine grazing maintains open herbaceous habitats and recycles nutrients, while historically horses transformed human agriculture, transport, and communication networks.", "Smithsonian Institution; National Geographic")
    ],
    "Sheep": [
        ("Identification", "The domestic sheep (Ovis aries) is a ruminant mammal of the family Bovidae featuring a thick crimped keratin fleece, rectangular horizontal pupils, a split upper lip, and a dental pad instead of upper incisors.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Domesticated in Mesopotamia 11,000–9,000 years ago from the wild mouflon (Ovis gmelini), sheep inhabit temperate pastures, upland hills, arid steppes, and mountainous grazing lands globally.", "FAO; Smithsonian Institution"),
        ("Diet", "Sheep are selective grazing ruminants that crop short grasses, forbs, and clover close to ground level, fermenting plant cellulose in a four-chambered stomach.", "Encyclopedia Britannica; FAO"),
        ("Behavior", "Sheep possess strong flocking and following instincts as an anti-predator defense, exhibit acute peripheral vision, and can recognize individual sheep and human faces for over two years.", "Animal Diversity Web (ADW); Nature"),
        ("Life cycle", "Ewes are seasonally polyestrous breeders with an approximately 5-month (147-day) gestation period yielding one to two lambs, reaching maturity around 6–12 months and living 10–12 years.", "Encyclopedia Britannica; FAO"),
        ("Ecological role", "Managed sheep flocks provide renewable wool, meat, and dairy products while preventing woody shrub encroachment on open grasslands and alpine meadows.", "FAO; National Geographic")
    ],
    "Spider": [
        ("Identification", "Spiders (order Araneae) are air-breathing chelicerate arthropods distinguished from insects by having eight legs, two body regions (cephalothorax and abdomen), no antennae, and abdominal silk-spinning spinnerets.", "Encyclopedia Britannica; World Spider Catalog"),
        ("Habitat", "Spiders occupy virtually every terrestrial habitat on Earth—from tropical forests, deserts, and grasslands to caves, freshwater margins, and human dwellings—except Antarctica.", "National Geographic; Animal Diversity Web (ADW)"),
        ("Diet", "Nearly all spiders are obligate predators feeding on insects and other arthropods; they subdue prey using venom-injecting chelicerae and externally liquefy tissues with digestive enzymes.", "Encyclopedia Britannica; Smithsonian Institution"),
        ("Behavior", "Spiders extend their legs hydraulically via hemolymph pressure and use diverse hunting tactics, ranging from geometric orb-web trapping to active visual stalking in jumping and wolf spiders.", "Animal Diversity Web (ADW); National Geographic"),
        ("Life cycle", "Female spiders wrap eggs in protective silk sacs; spiderlings hatch and grow through successive exoskeleton molts before reaching reproductive maturity, with lifespans from one year to over 20 years in mygalomorphs.", "Encyclopedia Britannica; American Arachnological Society"),
        ("Ecological role", "Spiders are indispensable biological pest regulators in natural and agricultural ecosystems, consuming an estimated 400–800 million tons of insects annually while serving as prey for birds and wasps.", "The Science of Nature; National Geographic")
    ],
    "Squirrel": [
        ("Identification", "Squirrels (family Sciuridae) are small-to-medium rodents characterized by a slender body, large eyes, sharp curved claws, a bushy tail, and open-rooted incisors that grow continuously throughout life.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Habitat", "Tree, ground, and flying squirrels inhabit deciduous and coniferous forests, woodlands, savannas, and urban parks across Eurasia, the Americas, and Africa.", "IUCN Red List; National Geographic"),
        ("Diet", "Squirrels are primarily herbivorous omnivores feeding on acorns, nuts, seeds, tree buds, fruits, and fungi, occasionally supplementing their diet with insects or bird eggs.", "Animal Diversity Web (ADW); Encyclopedia Britannica"),
        ("Behavior", "Tree squirrels practice scatter-hoarding of winter food caches, use reversible hind ankle joints to descend tree trunks headfirst, and employ their bushy tail for balance, warmth, and alarm signaling.", "National Geographic; Animal Diversity Web (ADW)"),
        ("Life cycle", "Squirrels typically produce one or two litters per year after a 35–44 day gestation period; altricial young are born blind and hairless, weaning at 6–10 weeks and living 6–12 years in the wild.", "Encyclopedia Britannica; Animal Diversity Web (ADW)"),
        ("Ecological role", "By burying thousands of nuts each autumn and leaving a portion unrecovered, scatter-hoarding squirrels serve as primary seed dispersers driving oak and forest regeneration.", "USDA Forest Service; National Geographic")
    ]
}


def build_vector_db():
    os.makedirs("./chroma_db", exist_ok=True)
    client = chromadb.PersistentClient(path="./chroma_db")
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    for old_name in ["animals_knowledge", "animal_knowledge", "animal_knowledge_missing_test"]:
        try:
            client.delete_collection(name=old_name)
        except Exception:
            pass

    collection = client.create_collection(
        name="animal_knowledge",
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    for animal_label, entries in KNOWLEDGE_BASE.items():
        for idx, (topic, text, sources) in enumerate(entries, start=1):
            documents.append(text)
            metadatas.append({
                "animal_label": animal_label,
                "topic": topic,
                "sources": sources
            })
            ids.append(f"{animal_label.lower()}_{idx:02d}")

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("Vektör veritabanı başarıyla güncellendi: './chroma_db'")
    print(f"Koleksiyon adı: 'animal_knowledge' | Toplam pasaj sayısı: {collection.count()}")


if __name__ == "__main__":
    build_vector_db()