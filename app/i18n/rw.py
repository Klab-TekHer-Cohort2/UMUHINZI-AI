"""Kinyarwanda text used by the farmer-facing system.

RULE: keep ALL farmer-facing wording here (greetings, menus, replies) so a
native speaker can review one file. Pest-specific treatment text lives in
`app/data/pests.json`, which is also marked for native review.

`spoken_reply()` is only for text-to-speech; written replies stay unchanged.

RW-CHECK = wording that still needs a native Kinyarwanda speaker / agronomist
to confirm before production.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

ADVICE_TEXT: dict[str, dict[str, str]] = {
    "shared.safety.1": {
        "rw": "Wambare uturindantoki, agapfukamunwa n'imyenda miremire.",
        "en": "Wear gloves, a mask and long clothes.",
    },
    "shared.safety.2": {
        "rw": "Ntusashe mu muyaga cyangwa ku zuba ryo hagati.",
        "en": "Do not spray in wind or midday sun.",
    },
    "shared.safety.3": {
        "rw": "Abana n'amatungo babegere kure y'umurima.",
        "en": "Keep children and animals away.",
    },
    "shared.safety.4": {
        "rw": "Ntukongere gukoresha ibikoresho bya muti.",
        "en": "Never reuse chemical containers.",
    },
    "shared.safety.5": {
        "rw": "Hubaha iminsi yo kugera isarura yandikwa ku kirango.",
        "en": "Respect the waiting days before harvest printed on the label.",
    },
    "shared.safety.6": {
        "rw": "Ugure gusa kwa mucuruzi wemewe kandi ubaze agronomiste wa sektori.",
        "en": "Buy only from a licensed agro-dealer and ask the sector agronomist.",
    },
    "shared.home_limited_proof": {
        "rw": "Uburyo bwo mu rugo bufite ibimenyetso bicye.",
        "en": "Home methods have limited proof.",
    },
    "shared.unverified_chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "shared.verified_chemical": {
        "rw": "Umuti wemewe ufite {ingredient}: ugure kwa mucuruzi wemewe kandi ukurikize ikirango.",
        "en": "Approved product containing {ingredient}: buy from a licensed agro-dealer and follow the label.",
    },
    "shared.verified_chemical_missing_dose": {
        "rw": "Umuti {ingredient} uvugwa mu gitabo, ariko ikipimo ntikivugwamo. Baza umukozi w'ubuhinzi w'umurenge ikipimo.",
        "en": "The product {ingredient} is mentioned in the book, but the dose is not given. Ask the sector agronomist for the dose.",
    },
    "shared.no_biological_cure": {
        "rw": "Nta buryo bwerekanwe bwo kuvura ibinyabuzima; komeza isuku y'umurima.",
        "en": "No biological cure is listed in the cited sources; keep field hygiene.",
    },
    "pest.fall_armyworm.recognise.1": {
        "rw": "Imyobo mishya mu mababi y'urumuri.",
        "en": "Fresh holes in the young whorl leaves.",
    },
    "pest.fall_armyworm.recognise.2": {
        "rw": "Amagi y'umweru cyangwa y'icyatsi ku mababi.",
        "en": "Creamy or white egg masses on leaves.",
    },
    "pest.fall_armyworm.recognise.3": {
        "rw": "Ifu y'umukara nk'umusenyi mu mababi.",
        "en": "Sawdust-like droppings in the whorl.",
    },
    "pest.fall_armyworm.damage": {
        "rw": "Uduhumbi turya amababi kandi twangiza igice cyo hagati.",
        "en": "Caterpillars eat leaves and can destroy the growing point.",
    },
    "pest.fall_armyworm.act_when": {
        "rw": "Uko ubona imyobo mishya cyangwa ifu mu bihingwa birenga 1 muri 5.",
        "en": "When you see fresh holes or droppings in more than 1 in 5 plants.",
    },
    "pest.fall_armyworm.step.cultural": {
        "rw": "Kura udukoko n'amagi ku mababi kabiri mu cyumweru saa kumi za mugitondo.",
        "en": "Handpick caterpillars and egg masses twice a week at about 6 in the morning.",
    },
    "pest.fall_armyworm.step.home.1": {
        "rw": "Shyira 20 g ya sabune isanzwe cyangwa detergent mu litiro 20 z'amazi. Ntukoreshe bleach cyangwa sabune y'umuti. Bikore hafi ikiyiko kimwe muri knapsack yuzuye. Usize mu mababi saa kumi za mugitondo cyangwa saa kumi n'ebyiri za nyuma. Ntuzakoreshe ivangwa rikomeye kuko rishobora gutwika amababi.",
        "en": "Mix 20 g of plain laundry soap or detergent in 20 litres of water. Do not use bleach or antiseptic soap. Use about 1 spoon in a full knapsack sprayer. Spray the whorl early morning or late afternoon. Do not use a stronger mix; it can burn the leaves.",
    },
    "pest.fall_armyworm.step.home.2": {
        "rw": "Vanga kg 2 z'ubutaka na kg 2 z'ivu ry'inkwi, ushyire akantu gato muri buri mwobo w'ibigori rimwe saa kumi za mugitondo.",
        "en": "Mix 2 kg of soil with 2 kg of wood ash and put one pinch in each maize whorl once in the early morning.",
    },
    "pest.fall_armyworm.step.home.3": {
        "rw": "Suka amazi cyangwa umusenyi mu mwobo w'igihingwa rimwe saa kumi za mugitondo nk'uburyo bw'ubutabazi.",
        "en": "Pour water or sand into the whorl once in the early morning as an emergency method.",
    },
    "pest.fall_armyworm.step.home.4": {
        "rw": "Shyira kg 3 z'amababi ya neem mu litiro 10 z'amazi ashyushye, ubireke iminsi 3, uvange, ubireke iminsi 4 yongeye, usie, wongere litiro 10 z'amazi, usize rimwe saa kumi za mugitondo.",
        "en": "Crush 3 kg of green neem leaves in 10 litres of warm water, rest 3 days, stir, rest 4 more days, sieve, add 10 litres of water and spray once in the early morning.",
    },
    "pest.fall_armyworm.step.biological": {
        "rw": "Koresha umuti wa Bacillus thuringiensis wemewe ukurikize ikirango rimwe saa kumi za mugitondo uduhumbi tuba duto.",
        "en": "Use a registered Bacillus thuringiensis product at the label rate once in the early morning when larvae are small.",
    },
    "pest.fall_armyworm.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "pest.maize_stalk_borer.recognise.1": {
        "rw": "Imyobo mito mu mababi y'urumuri.",
        "en": "Small holes in straight lines on young leaves.",
    },
    "pest.maize_stalk_borer.recognise.2": {
        "rw": "Ifu mu giti n'umutima w'igihingwa wumye.",
        "en": "Droppings in the stem and a dead heart.",
    },
    "pest.maize_stalk_borer.recognise.3": {
        "rw": "Uduhumbi mu giti cyacibwemo.",
        "en": "A caterpillar inside a split stem.",
    },
    "pest.maize_stalk_borer.damage": {
        "rw": "Uduhumbi twacukura mu giti, tukacyangiza kandi tukica igihingwa.",
        "en": "Larvae bore into stems, weaken them and can kill the plant.",
    },
    "pest.maize_stalk_borer.act_when": {
        "rw": "Iyo 1 muri 10 y'ibihingwa bito ifite umwobo cyangwa umutima wumye.",
        "en": "When 1 in 10 young plants shows holes or a dead heart.",
    },
    "pest.maize_stalk_borer.step.cultural": {
        "rw": "Hindura ibigori n'ibishyimbo buri gihe kimwe. Senya ibisigari by'ibigori rimwe nyuma y'isarura. Bikore mbere y'imvura.",
        "en": "Rotate one maize season with one bean season. Destroy old maize stalks once after harvest. Do this before the rains.",
    },
    "pest.maize_stalk_borer.step.home.1": {
        "rw": "Shyira icupa rimwe ry'ivu mu mwobo wa buri gihingwa kitoya. Bikore rimwe nyuma y'ibyumweru 3. Bikore saa kumi za mugitondo.",
        "en": "Put one bottle cap of ash in each young plant funnel. Do it once at 3 weeks after planting. Do it in the early morning.",
    },
    "pest.maize_stalk_borer.step.home.2": {
        "rw": "Shyira g 10 z'ifu ya neem mu litiro 15 z'amazi kuri ibihingwa 20 buri minsi 8 kugeza 10, saa kumi za mugitondo.",
        "en": "Apply 10 g of neem powder in 15 litres of water to 20 plants every 8 to 10 days, in the early morning.",
    },
    "pest.maize_stalk_borer.step.biological": {
        "rw": "Shyira ikarita imwe y'udusimba ba Cotesia flavipes rimwe mu gihe cy'amagi, saa kumi za mugitondo, aho iboneka.",
        "en": "Place one card with Cotesia flavipes parasitic wasps once at first egg laying, in the early morning, where available.",
    },
    "pest.maize_stalk_borer.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "pest.cassava_mosaic.recognise.1": {
        "rw": "Ibibara by'umuhondo n'icyatsi ku mababi.",
        "en": "Pale yellow and green mosaic patches on leaves.",
    },
    "pest.cassava_mosaic.recognise.2": {
        "rw": "Amababi yagoretse.",
        "en": "Twisted or distorted leaves.",
    },
    "pest.cassava_mosaic.recognise.3": {
        "rw": "Igihingwa kigenda gahoro kandi gifite imizi mito.",
        "en": "A stunted plant with few roots.",
    },
    "pest.cassava_mosaic.damage": {
        "rw": "Imizi iba mito kandi umusaruro ugabanuka.",
        "en": "Fewer and smaller roots reduce the harvest.",
    },
    "pest.cassava_mosaic.act_when": {
        "rw": "Uko ubona igihingwa cya mbere cyangiritse, ukure kimwe saa kumi za mugitondo.",
        "en": "When you see the first plant with mosaic, remove it the same morning.",
    },
    "pest.cassava_mosaic.step.cultural": {
        "rw": "Tera ibiti byemewe bitarwaye rimwe mu gihe cyo kuytera. Sura umurima buri cyumweru. Bikore saa kumi za mugitondo.",
        "en": "Plant certified virus-free cuttings once at planting. Inspect the field every week. Do it in the morning.",
    },
    "pest.cassava_mosaic.step.home.1": {
        "rw": "Kura igihingwa cyanduye. Kisenye kure y'umurima uko kibonwa. Bikore saa kumi za mugitondo.",
        "en": "Uproot the infected plant. Destroy it away from the field as soon as you see it. Do it in the early morning.",
    },
    "pest.cassava_mosaic.step.biological": {
        "rw": "Nta buryo bwerekanwe bwo kuvura virusi; irinde gukoresha imiti idakenewe.",
        "en": "No proven biological cure is listed for the virus; avoid unnecessary sprays.",
    },
    "pest.cassava_mosaic.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "pest.bean_fly.recognise.1": {
        "rw": "Utudomo duto tw'umuhondo hafi y'ishami ry'amababi.",
        "en": "Tiny yellow punctures near the base of leaves.",
    },
    "pest.bean_fly.recognise.2": {
        "rw": "Imirongo y'ifeza munsi y'amababi.",
        "en": "Silvery tunnels under the leaves.",
    },
    "pest.bean_fly.recognise.3": {
        "rw": "Igiti cy'ibishyimbo cyabyibaye hasi.",
        "en": "A swollen bean stem base at soil level.",
    },
    "pest.bean_fly.damage": {
        "rw": "Uduhumbi turya mu giti no mu mizi, ibishyimbo byuma bigahinga gahoro.",
        "en": "Maggots feed in stems and roots, so seedlings yellow and wilt.",
    },
    "pest.bean_fly.act_when": {
        "rw": "Iyo 1 muri 10 y'ibihingwa ito ifite umuhondo cyangwa imirongo.",
        "en": "When 1 in 10 seedlings shows yellowing or tunnels.",
    },
    "pest.bean_fly.step.cultural": {
        "rw": "Tera ibishyimbo nyuma y'iminsi 3 y'imvura ya mbere. Shyira ubutaka hafi y'igiti nyuma y'ibyumweru 2 kugeza 3. Bikore rimwe saa kumi za mugitondo.",
        "en": "Plant beans 3 days after the first rains. Ridge soil around the stems 2 to 3 weeks after emergence. Do it once in the early morning.",
    },
    "pest.bean_fly.step.home.1": {
        "rw": "Kura ibihingwa byumye. Bisengere kure y'umurima uko bibonwa. Bikore saa kumi za mugitondo.",
        "en": "Uproot withered plants. Destroy them away from the field as soon as you see them. Do it in the early morning.",
    },
    "pest.bean_fly.step.home.2": {
        "rw": "Usize umuti wa neem ukurikize ikirango buri minsi 7, saa kumi za mugitondo cyangwa saa kumi n'ebyiri za nyuma.",
        "en": "Spray a neem-based product at the label rate every 7 days, in the early morning or late afternoon.",
    },
    "pest.bean_fly.step.biological": {
        "rw": "Koresha umuti wa azadirachtin ukurikize ikirango rimwe buri cyumweru saa kumi n'ebyiri za nyuma.",
        "en": "Use an azadirachtin-based product at the label rate once weekly in the late afternoon.",
    },
    "pest.bean_fly.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "pest.banana_bacterial_wilt.recognise.1": {
        "rw": "Amababi y'umuhondo agabanywa n'izuba.",
        "en": "Yellow leaves that wilt in the heat.",
    },
    "pest.banana_bacterial_wilt.recognise.2": {
        "rw": "Umutobe wera uva mu giti cyangwa ku muzingo.",
        "en": "White sap from a cut stem or bunch.",
    },
    "pest.banana_bacterial_wilt.recognise.3": {
        "rw": "Imbuto z'igitoke zera imburagihe.",
        "en": "Premature ripening of the banana bunch.",
    },
    "pest.banana_bacterial_wilt.damage": {
        "rw": "Igitoke kirapfa kandi imbuto zacyo ntizishobora kurya.",
        "en": "The plant dies and its bunch becomes inedible.",
    },
    "pest.banana_bacterial_wilt.act_when": {
        "rw": "Uko ubona igitoke cya mbere cyarwaye, ukure uko cyunye saa kumi za mugitondo.",
        "en": "When you see the first wilted plant, remove it the same morning.",
    },
    "pest.banana_bacterial_wilt.step.cultural": {
        "rw": "Kura igitoke cyose cyarwaye uko kibonwa. Bikore saa kumi za mugitondo. Sukura ibikoresho nyuma ya buri giti.",
        "en": "Remove the whole infected plant as soon as you see it. Do it in the early morning. Clean tools after every plant.",
    },
    "pest.banana_bacterial_wilt.step.home.1": {
        "rw": "Kura uruyungo rw'igitoke n'amaboko. Bikore rimwe mu gihe cyo kurera. Bikore saa kumi za mugitondo. Ntukoreshe icyuma.",
        "en": "Remove the male bud by hand. Do it once at flowering. Do it in the early morning. Do not use a knife.",
    },
    "pest.banana_bacterial_wilt.step.biological": {
        "rw": "Shyira ivu ry'inkwi mu mwobo wo kuytera rimwe saa kumi za mugitondo.",
        "en": "Apply wood ash to the planting hole once at planting in the early morning.",
    },
    "pest.banana_bacterial_wilt.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "pest.potato_late_blight.recognise.1": {
        "rw": "Ibibara byirabura by'amazi ku mababi.",
        "en": "Water-soaked dark spots on leaves.",
    },
    "pest.potato_late_blight.recognise.2": {
        "rw": "Ifu y'umweru munsi y'amababi.",
        "en": "White mould under the leaves.",
    },
    "pest.potato_late_blight.recognise.3": {
        "rw": "Ibirayi bifite ibara ry'umukara munsi y'urukindo.",
        "en": "Brown rot under the tuber skin.",
    },
    "pest.potato_late_blight.damage": {
        "rw": "Amababi n'ibiti birapfa kandi ibirayi byangirika.",
        "en": "Leaves and stems die and tubers rot.",
    },
    "pest.potato_late_blight.act_when": {
        "rw": "Uko ubona ikibara cya mbere, ukora uwo munsi saa kumi za mugitondo.",
        "en": "At the first dark spot, act the same day in the early morning.",
    },
    "pest.potato_late_blight.step.cultural": {
        "rw": "Tera imbuto zemewe rimwe mu gihe cyo kuytera. Sura umurima buri minsi 2 kugeza 3. Bikore saa kumi za mugitondo.",
        "en": "Plant certified seed once at planting. Inspect the field every 2 to 3 days. Do it in the early morning.",
    },
    "pest.potato_late_blight.step.home.1": {
        "rw": "Kura amababi yanduye. Yasengere kure y'umurima uko yaboneka. Bikore saa kumi za mugitondo.",
        "en": "Remove diseased leaves. Destroy them away from the field as soon as you see them. Do it in the early morning.",
    },
    "pest.potato_late_blight.step.biological": {
        "rw": "Nta buryo bwerekanwe bwo kuvura ibinyabuzima; guma usukura umurima buri cyumweru.",
        "en": "No biological cure is listed in the cited sources; keep field hygiene weekly.",
    },
    "pest.potato_late_blight.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.chewing_insect.recognise.1": {
        "rw": "Imyobo mishya ku mababi.",
        "en": "Fresh holes in leaves.",
    },
    "category.chewing_insect.recognise.2": {
        "rw": "Uduhumbi cyangwa ifu mu mababi y'urumuri.",
        "en": "Caterpillars or droppings in the whorl.",
    },
    "category.chewing_insect.recognise.3": {
        "rw": "Impande z'amababi zirashye.",
        "en": "Ragged leaf edges.",
    },
    "category.chewing_insect.damage": {
        "rw": "Amababi ararywa kandi umusaruro ugabanuka.",
        "en": "Leaves are eaten and the harvest falls.",
    },
    "category.chewing_insect.act_when": {
        "rw": "Iyo imyobo mishya iboneka mu bihingwa birenga 1 muri 5.",
        "en": "When fresh holes are found in more than 1 in 5 plants.",
    },
    "category.chewing_insect.step.cultural": {
        "rw": "Raba ibihingwa 10 mu bice 5 buri munsi saa kumi za mugitondo kandi ukure uduhumbi kabiri mu cyumweru.",
        "en": "Inspect 10 plants in 5 spots every morning and handpick larvae twice a week.",
    },
    "category.chewing_insect.step.home.1": {
        "rw": "Shyira 20 g ya sabune isanzwe cyangwa detergent, idafite bleach cyangwa sabune y'umuti, mu litiro 20 z'amazi, usize saa kumi za mugitondo cyangwa saa kumi n'ebyiri za nyuma.",
        "en": "Mix 20 g of plain laundry soap or detergent, no bleach and no antiseptic soap, in 20 litres of water and spray early morning or late afternoon.",
    },
    "category.chewing_insect.step.biological": {
        "rw": "Koresha umuti wa Bacillus thuringiensis wemewe ukurikize ikirango rimwe saa kumi za mugitondo uduhumbi tuba duto.",
        "en": "Use a registered Bacillus thuringiensis product at the label rate once in the early morning when larvae are small.",
    },
    "category.chewing_insect.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.sucking_insect.recognise.1": {
        "rw": "Udukoko duto munsi y'amababi.",
        "en": "Tiny insects under leaves.",
    },
    "category.sucking_insect.recognise.2": {
        "rw": "Amababi y'umuhondo.",
        "en": "Yellowing leaves.",
    },
    "category.sucking_insect.recognise.3": {
        "rw": "Umutobe w'isukari n'ibihumyo by'umukara.",
        "en": "Sticky honeydew and sooty mould.",
    },
    "category.sucking_insect.damage": {
        "rw": "Udukoko tunywa amazi y'igihingwa kandi dushobora kwanduza virusi.",
        "en": "Sap feeding weakens plants and can spread viruses.",
    },
    "category.sucking_insect.act_when": {
        "rw": "Iyo udukoko tuboneka mu bihingwa birenga 1 muri 5.",
        "en": "When tiny insects are seen on more than 1 in 5 plants.",
    },
    "category.sucking_insect.step.cultural": {
        "rw": "Raba munsi y'amababi 10 buri munsi saa kumi za mugitondo kandi ukure amababi yanduye kabiri mu cyumweru.",
        "en": "Inspect the undersides of 10 leaves every morning and remove badly infested leaves twice a week.",
    },
    "category.sucking_insect.step.home.1": {
        "rw": "Shyira 20 g ya sabune isanzwe cyangwa detergent, idafite bleach cyangwa sabune y'umuti, mu litiro 20 z'amazi, usize munsi y'amababi saa kumi za mugitondo cyangwa saa kumi n'ebyiri za nyuma.",
        "en": "Mix 20 g of plain laundry soap or detergent, no bleach and no antiseptic soap, in 20 litres of water and spray leaf undersides early morning or late afternoon.",
    },
    "category.sucking_insect.step.biological": {
        "rw": "Koresha umuti wa neem wemewe ukurikize ikirango rimwe buri cyumweru saa kumi za mugitondo.",
        "en": "Use a registered neem-based product at the label rate once weekly in the early morning.",
    },
    "category.sucking_insect.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.fungal_disease.recognise.1": {
        "rw": "Ibibara by'umukara cyangwa by'amazi ku mababi.",
        "en": "Dark or water-soaked spots on leaves.",
    },
    "category.fungal_disease.recognise.2": {
        "rw": "Ifu y'umweru munsi y'amababi.",
        "en": "White mould under leaves.",
    },
    "category.fungal_disease.recognise.3": {
        "rw": "Ibibara byiyongera nyuma y'imvura.",
        "en": "Spots spread after rain.",
    },
    "category.fungal_disease.damage": {
        "rw": "Amababi n'ibiti birapfa kandi umusaruro ugabanuka.",
        "en": "Leaves and stems die and yield falls.",
    },
    "category.fungal_disease.act_when": {
        "rw": "Uko ubona ikibara cya mbere, ukora uwo munsi saa kumi za mugitondo.",
        "en": "At the first spot, act the same morning.",
    },
    "category.fungal_disease.step.cultural": {
        "rw": "Kura amababi yanduye uwo munsi saa kumi za mugitondo, ushyire intera ikwiye rimwe mu gihe cyo kuytera.",
        "en": "Remove diseased leaves the same morning and space plants correctly once at planting.",
    },
    "category.fungal_disease.step.home.1": {
        "rw": "Kura amababi yanduye ubisengere kure y'umurima buri minsi 2 kugeza 3 saa kumi za mugitondo.",
        "en": "Remove and destroy infected leaves every 2 to 3 days in the early morning.",
    },
    "category.fungal_disease.step.biological": {
        "rw": "Nta buryo bwerekanwe bwo kuvura ibinyabuzima; komeza isuku y'umurima buri cyumweru.",
        "en": "No biological cure is listed in the cited sources; keep field hygiene weekly.",
    },
    "category.fungal_disease.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.bacterial_disease.recognise.1": {
        "rw": "Amababi yuma ariko agumana ibara ry'icyatsi.",
        "en": "Wilting leaves that stay green.",
    },
    "category.bacterial_disease.recognise.2": {
        "rw": "Umutobe wera uva mu giti.",
        "en": "White sap from a cut stem.",
    },
    "category.bacterial_disease.recognise.3": {
        "rw": "Igiti cyangwa imbuto biraba.",
        "en": "Stem or bunch rot.",
    },
    "category.bacterial_disease.damage": {
        "rw": "Igiti cyose gishobora gupfa kandi umusaruro ukabura.",
        "en": "The whole plant can die and the crop is lost.",
    },
    "category.bacterial_disease.act_when": {
        "rw": "Uko ubona igihingwa cya mbere cyarwaye, ukora uwo munsi saa kumi za mugitondo.",
        "en": "At the first wilted plant, act the same morning.",
    },
    "category.bacterial_disease.step.cultural": {
        "rw": "Kura igihingwa cyanduye uwo munsi saa kumi za mugitondo, usukure ibikoresho nyuma ya buri gihingwa.",
        "en": "Remove the infected plant the same morning and disinfect tools after every plant.",
    },
    "category.bacterial_disease.step.home.1": {
        "rw": "Sengera ibisigari by'igihingwa kure y'umurima rimwe uwo munsi saa kumi za mugitondo.",
        "en": "Destroy infected plant debris away from the field once the same morning.",
    },
    "category.bacterial_disease.step.biological": {
        "rw": "Nta buryo bwerekanwe bwo kuvura bagiteri; koresha ibimera byemewe rimwe mu kuytera.",
        "en": "No biological cure is listed; use certified planting material once at planting.",
    },
    "category.bacterial_disease.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.viral_disease.recognise.1": {
        "rw": "Ibibara by'umuhondo n'icyatsi ku mababi.",
        "en": "Yellow and green mosaic patches.",
    },
    "category.viral_disease.recognise.2": {
        "rw": "Amababi yagoretse.",
        "en": "Curled leaves.",
    },
    "category.viral_disease.recognise.3": {
        "rw": "Igihingwa kigenda gahoro.",
        "en": "A stunted plant.",
    },
    "category.viral_disease.damage": {
        "rw": "Imizi cyangwa imbuto biba bike.",
        "en": "Fewer roots or fruits are produced.",
    },
    "category.viral_disease.act_when": {
        "rw": "Uko ubona igihingwa cya mbere cyanduye, ukure saa kumi za mugitondo.",
        "en": "At the first infected plant, remove it the same morning.",
    },
    "category.viral_disease.step.cultural": {
        "rw": "Tera ibimera byemewe bitarwaye rimwe mu kuytera, usure umurima buri cyumweru saa kumi za mugitondo.",
        "en": "Plant certified disease-free material once at planting and inspect weekly in the morning.",
    },
    "category.viral_disease.step.home.1": {
        "rw": "Kura igihingwa cyanduye usenye kure y'umurima uwo munsi saa kumi za mugitondo.",
        "en": "Uproot and destroy the infected plant away from the field the same morning.",
    },
    "category.viral_disease.step.biological": {
        "rw": "Nta buryo bwerekanwe bwo kuvura virusi; irinde imiti idakenewe.",
        "en": "No proven biological cure is listed; avoid unnecessary sprays.",
    },
    "category.viral_disease.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.nutrient_or_soil.recognise.1": {
        "rw": "Umuhondo ungiranye ku mababi y'ashaje.",
        "en": "Even yellowing of older leaves.",
    },
    "category.nutrient_or_soil.recognise.2": {
        "rw": "Gukura gahoro mu bice bimwe.",
        "en": "Slow growth in patches.",
    },
    "category.nutrient_or_soil.recognise.3": {
        "rw": "Amababi mato.",
        "en": "Small leaves.",
    },
    "category.nutrient_or_soil.damage": {
        "rw": "Gukura nabi bigabanya umusaruro.",
        "en": "Poor growth reduces the harvest.",
    },
    "category.nutrient_or_soil.act_when": {
        "rw": "Iyo umuhondo cyangwa gukura gahoro biboneka mu bihingwa birenga 1 muri 5.",
        "en": "When yellowing or stunting appears in more than 1 in 5 plants.",
    },
    "category.nutrient_or_soil.step.cultural": {
        "rw": "Shyira ifumbire y'amatungo t 10 kuri hegitari rimwe mbere y'imvura, usure umurima buri cyumweru saa kumi za mugitondo.",
        "en": "Apply 10 tonnes of farm yard manure per hectare once before planting and inspect weekly in the morning.",
    },
    "category.nutrient_or_soil.step.home.1": {
        "rw": "Shyira ifumbire mvaruganda hafi ya buri gihingwa rimwe mu kuytera saa kumi za mugitondo.",
        "en": "Place compost around each plant once at planting in the early morning.",
    },
    "category.nutrient_or_soil.step.biological": {
        "rw": "Nta muti w'ibinyabuzima wemewe mu nyandiko zavuzwe; baza agronomiste gukora isuzuma ry'ubutaka rimwe muri iyi minsi.",
        "en": "No biological product is listed in the cited sources; ask the agronomist for a soil test once this season.",
    },
    "category.nutrient_or_soil.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.water_or_weather.recognise.1": {
        "rw": "Igihingwa kicika ku zuba.",
        "en": "Wilting in hot hours.",
    },
    "category.water_or_weather.recognise.2": {
        "rw": "Ibibara by'amazi nyuma y'imvura.",
        "en": "Water-soaked spots after rain.",
    },
    "category.water_or_weather.recognise.3": {
        "rw": "Ibyangizo by'umuyaga cyangwa urubura.",
        "en": "Wind or hail damage.",
    },
    "category.water_or_weather.damage": {
        "rw": "Ibihingwa byuma, ibibara byiyongera kandi umusaruro ugabanuka.",
        "en": "Plants dry, spots spread and yield falls.",
    },
    "category.water_or_weather.act_when": {
        "rw": "Iyo icika ryakomeje nyuma yo kuhira igihe kirenga kimwe cya mugitondo.",
        "en": "When wilting persists after watering for more than one morning.",
    },
    "category.water_or_weather.step.cultural": {
        "rw": "Hira rimwe saa kumi za mugitondo, urabe amababi buri minsi 2 kugeza 3 nyuma y'imvura.",
        "en": "Water once in the early morning and inspect leaves every 2 to 3 days after rain.",
    },
    "category.water_or_weather.step.home.1": {
        "rw": "Kura amababi yavunitse uwo munsi saa kumi za mugitondo nyuma y'umuyaga.",
        "en": "Remove broken leaves the same morning after a storm.",
    },
    "category.water_or_weather.step.biological": {
        "rw": "Nta muti w'ibinyabuzima wemewe mu nyandiko zavuzwe; kura ibyatsi buri cyumweru.",
        "en": "No biological product is listed in the cited sources; keep weeds down weekly.",
    },
    "category.water_or_weather.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
    "category.unknown.recognise.1": {
        "rw": "Ikimenyetso ntikihuye n'ibyo tuzi.",
        "en": "Symptoms do not match a known problem.",
    },
    "category.unknown.recognise.2": {
        "rw": "Ibihingwa bitandukanye bifite ibimenyetso bitandukanye.",
        "en": "Different plants show different signs.",
    },
    "category.unknown.recognise.3": {
        "rw": "Nta cyonnyi cyangwa ikibara kigaragara neza.",
        "en": "No clear insect or spot is visible.",
    },
    "category.unknown.damage": {
        "rw": "Impamvu ntiramenyekana.",
        "en": "The cause is not yet known.",
    },
    "category.unknown.act_when": {
        "rw": "Iyo utarabona impamvu nyuma yo kureba kabiri.",
        "en": "When you cannot name the cause after two looks.",
    },
    "category.unknown.step.cultural": {
        "rw": "Raba ibihingwa 10 mu bice 5 rimwe saa kumi za mugitondo.",
        "en": "Walk the field once in the early morning and count 10 plants in 5 spots.",
    },
    "category.unknown.step.home.1": {
        "rw": "Sobanura ikihingwa n'ikimenyetso kuri telefoni uwo munsi.",
        "en": "Describe the crop and symptom by phone once the same day.",
    },
    "category.unknown.step.biological": {
        "rw": "Ntugashyire umuti wiryo uwo ari we wese mbere yo kumenya impamvu.",
        "en": "Do not apply any product until the cause is known.",
    },
    "category.unknown.step.chemical": {
        "rw": "Baza agronomiste wa sektori cyangwa umucuruzi wemewe kugira ngo baguhe umuti wemewe.",
        "en": "Ask your sector agronomist or a licensed agro-dealer for an approved product.",
    },
}


def advice_text(key: str, language: str = "rw") -> str:
    item = ADVICE_TEXT.get(key, {})
    return item.get(language) or item.get("rw") or ""


# RW-CHECK: "Twahisemo" = "we have chosen/identified". Confirm natural wording.
DIAGNOSIS_REPLY = (
    "Icyiciro: {category}. "
    "Twahisemo: {name}. "
    "Icyo wakora: {steps} "
    "Kugira ngo bitazongere: {prevention}"
)

# RW-CHECK: category-level reply when no specific pest is confident enough.
CATEGORY_REPLY = (
    "Icyiciro: {category}. {advice} "
    "Ibi ni inama rusange. Baza umujyanama w'ubuhinzi."
)

# RW-CHECK: low-confidence wording. Should sound polite and easy to understand
# when heard on a phone call.
LOW_CONFIDENCE_REPLY = (
    "Ntabwo numvise neza. Nyamuneka subiramo utubaze: "
    "ni ikihe kibimera kibabaje, kandi amababi cyangwa ibimera bigaragaza iki? "
    "Urugero: amababi y'ibigori arashye kandi afite uduhumbi."
)

# RW-CHECK: gentle reminder that this is general advice, not a field visit.
DIAGNOSIS_DISCLAIMER = "Ibi ni inama rusange. Baza n'umujyanama w'ubuhinzi."

# Kept for safety if a pest id is missing from the knowledge base.
PEST_NOT_FOUND_REPLY = "Ntabwo nabonye iyi ndwara mu bubumenyi bwanjye."

# RW-CHECK: spoken when speech recognition returns nothing (noisy call, expired
# token, timeout, or silence). Keep it short for a live call.
ASR_REPEAT_REPLY = (
    "Ntabwo numvise amajwi neza. Nyamuneka subiramo cyangwa uvuge buhoro: "
    "ni ikihe kibimera kibabaje, kandi amababi bigaragaza iki?"
)

# RW-CHECK: outbreak early-warning alert sent to farmers/cooperatives. Confirm
# natural Kinyarwanda and adjust length for SMS before production.
OUTBREAK_ALERT = (
    "Iki ni ubutumwa bwihutirwa: mu gace ka {sector}, abahinzi {count} "
    "bavuze ikibazo cya {pest} mu minsi {days} ishize. Nyamuneka sura "
    "imyaka yawe vuba, ukure ibihingwa birwaye, kandi ubaze umujyanama "
    "w'ubuhinzi."
)


# --- Africa's Talking USSD and voice menus ---------------------------------
# Everything below is farmer-facing wording. Every Kinyarwanda string is
# marked RW-CHECK for review by a native speaker / agronomist before production.

USSD_WELCOME = "Muraho kuri Umuhinzi AI! Hitamo ururimi: 1 Ikinyarwanda 2 English"  # RW-CHECK
LANGUAGE_EN_NOTICE = "English selected. Kinyarwanda menus are used in this demo."
USSD_DISTRICT = "Hitamo akarere: 1 Gasabo 2 Kicukiro 3 Nyarugenge 4 Andika izina"  # RW-CHECK
USSD_DISTRICT_OTHER = "Andika izina rya akarere kawe:"  # RW-CHECK
USSD_SECTOR = "Hitamo sektori: 1 Kacyiru 2 Remera 3 Kimihurura 4 Andika izina"  # RW-CHECK
USSD_SECTOR_OTHER = "Andika izina rya sektori yawe:"  # RW-CHECK
USSD_MAIN_MENU = "Hitamo: 1 Sobanura ikibazo 2 Inama ku cyonnyi 3 Ibyihutirwa"  # RW-CHECK
USSD_SYMPTOMS = (  # RW-CHECK
    "Ikimenyetso: 1 Amababi y'ibigori arashye 2 Inyo mu giti "
    "3 Imyumbati y'umuhondo 4 Isazi y'ibishyimbo 5 Ibitoke biraba "
    "6 Ibirayi 7 Andika ubwawe"
)
USSD_SYMPTOM_OTHER = "Andika ikimenyetso cy'ibihingwa byawe:"  # RW-CHECK
USSD_PESTS = (  # RW-CHECK
    "Cyonnyi: 1 Inyo y'ibigori 2 Inyo y'umushyitsi 3 Mosaic "
    "4 Isazi y'ibishyimbo 5 Igitoke 6 Ibirayi"
)
USSD_ALERT_NONE = "Nta byihutirwa muri sektori yawe ubu."  # RW-CHECK
USSD_ALERT = "Ibyihutirwa muri {sector}: {message}"  # RW-CHECK
USSD_INVALID = "Ntibyemewe. Subiramo ushyiremo umubare ukwiye."  # RW-CHECK

SHORT_DIAGNOSIS_REPLY = "Icyiciro: {category}. {name}: {step}"  # RW-CHECK
SHORT_CATEGORY_REPLY = "Icyiciro: {category}. {advice}"  # RW-CHECK
SHORT_LOW_CONFIDENCE_REPLY = (  # RW-CHECK
    "Ntabwo numvise neza. Subiramo uvuge ikihingwa n'ikimenyetso cyacyo."
)
OUTBREAK_NOTICE = " Hari ubutumwa bwihutirwa muri sektori yawe."  # RW-CHECK

VOICE_WELCOME = (  # RW-CHECK
    "Muraho kuri Umuhinzi AI. Tugufashije kumenya ikibazo cy'ibihingwa byawe."
)
VOICE_DISTRICT = "Hitamo akarere: kanda 1 Gasabo, 2 Kicukiro, 3 Nyarugenge."  # RW-CHECK
VOICE_SECTOR = "Hitamo sektori: kanda 1 Kacyiru, 2 Remera, 3 Kimihurura."  # RW-CHECK
VOICE_MENU = (  # RW-CHECK
    "Kanda 1 usobanure ikibazo, 2 wumve inama ku cyonnyi, "
    "3 wumve ibyihutirwa bya sektori."
)
VOICE_RECORD = "Vuga muri make ikibazo cy'ibihingwa byawe, hanyuma uhagarike."  # RW-CHECK
VOICE_PESTS = (  # RW-CHECK
    "Hitamo cyonnyi: kanda 1 Inyo y'ibigori, 2 Inyo y'umushyitsi, "
    "3 Mosaic, 4 Isazi y'ibishyimbo, 5 Igitoke, 6 Ibirayi."
)
VOICE_REPEAT = "Ntabwo numvise amajwi neza. Subiramo cyangwa uvuge buhoro."  # RW-CHECK
VOICE_GOODBYE = (  # RW-CHECK
    "Murakoze. Ibi ni inama rusange; baza umujyanama w'ubuhinzi."
)

# Web phone (dashboard Call tab). Spoken by TTS with the same pause handling.
WEB_CALL_GREETING = (  # RW-CHECK
    "Muraho. Ndi Umuhinzi AI. Vuga ikibazo cy'ibihingwa byawe."
)
WEB_CALL_OUTBREAK_WARNING = (  # RW-CHECK
    "Iburira: {pest} iri gukwirakwira {place}. "
    "Genzura {crop} kabiri mu cyumweru."
)

MAX_SPOKEN_SENTENCES = 4
MAX_SPOKEN_WORDS_PER_SENTENCE = 12

_ONES = {
    0: "zeru",
    1: "imwe",
    2: "kabiri",
    3: "eshatu",
    4: "kane",
    5: "eshanu",
    6: "esheshatu",
    7: "karindwi",
    8: "umunani",
    9: "icyenda",
    10: "icumi",
    11: "cumi n'imwe",
    12: "cumi na kabiri",
    13: "cumi na eshatu",
    14: "cumi na kane",
    15: "cumi n'eshanu",
    16: "cumi na esheshatu",
    17: "cumi na karindwi",
    18: "cumi n'umunani",
    19: "cumi n'icyenda",
    20: "makumyabiri",
}

_TENS = {
    30: "mirongo itatu",
    40: "mirongo ine",
    50: "mirongo itanu",
    60: "mirongo itandatu",
    70: "mirongo karindwi",
    80: "mirongo umunani",
    90: "mirongo icyenda",
}


@lru_cache(maxsize=1)
def _pest_name_map() -> dict[str, str]:
    path = Path(__file__).resolve().parent.parent / "data" / "pests.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}

    for pest in payload["pests"]:
        name_rw = pest["name_rw"].split("(", 1)[0].strip()
        name_rw = name_rw[:1].lower() + name_rw[1:]
        name_en = pest["name_en"].strip()
        mapping[name_en.casefold()] = name_rw
        without_disease = re.sub(r"\s+disease$", "", name_en, flags=re.IGNORECASE)
        mapping[without_disease.casefold()] = name_rw

    return mapping


def _with_and(word: str) -> str:
    return f"n'{word}" if word[:1].lower() in {"a", "e", "i", "o", "u"} else f"na {word}"


def _read_integer(value: str) -> str:
    try:
        number = int(value)
    except ValueError:
        return " ".join(_ONES.get(int(char), char) for char in value if char.isdigit())

    if number < 0:
        return f"ubusa {_read_integer(str(-number))}"
    if number <= 20:
        return _ONES.get(number, str(number))
    if number < 100:
        tens, ones = divmod(number, 10)
        if ones == 0:
            return _TENS[tens * 10]
        return f"{_TENS[tens * 10]} {_with_and(_ONES[ones])}"
    if number == 100:
        return "ijana"
    return " ".join(_ONES.get(int(char), char) for char in value)


def _read_number(value: str) -> str:
    return " ".join(_read_integer(part) for part in value.split(".") if part)


def _clean_for_speech(text: str) -> str:
    cleaned = " ".join(text.split())
    cleaned = re.sub(r"\([^)]*\)|\[[^\]]*\]|\{[^}]*\}", " ", cleaned)

    pest_names = _pest_name_map()
    for name_en, name_rw in pest_names.items():
        cleaned = re.sub(
            rf"\b{re.escape(name_en)}\b",
            name_rw,
            cleaned,
            flags=re.IGNORECASE,
        )
    for name_rw in dict.fromkeys(pest_names.values()):
        cleaned = re.sub(
            rf"\b{re.escape(name_rw)}\b",
            name_rw,
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*%",
        lambda match: f"{_read_number(match.group(1))} ku ijana",
        cleaned,
    )
    cleaned = re.sub(
        r"\d+(?:\.\d+)?",
        lambda match: _read_number(match.group(0)),
        cleaned,
    )
    cleaned = re.sub(r"[^0-9A-Za-zÀ-ÿ'\u2019\s.,;:!?]", " ", cleaned)

    for label in ("Icyiciro", "Icyo wakora", "Kugira ngo bitazongere"):
        cleaned = re.sub(
            rf"\b{re.escape(label)}\s*:?\s*",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    return re.sub(r"\bTwahisemo\s*:", "Twahisemo", cleaned, flags=re.IGNORECASE)


def _spoken_sentences(cleaned: str) -> list[str]:
    parts = [
        part.strip()
        for part in re.split(r"[.!?;:,]+", cleaned)
        if part.strip()
    ]
    return [re.sub(r"\s+", " ", part).strip(" ,") for part in parts]


def spoken_reply(text: str) -> str:
    """Rewrite written Kinyarwanda advice for short, speakable TTS sentences."""
    if not text or not text.strip():
        return ""

    sentences = []
    for part in _spoken_sentences(_clean_for_speech(text))[:MAX_SPOKEN_SENTENCES]:
        words = part.split()
        if len(words) > MAX_SPOKEN_WORDS_PER_SENTENCE:
            part = " ".join(words[:MAX_SPOKEN_WORDS_PER_SENTENCE])
        if part:
            sentences.append(f"{part}.")

    return " ".join(sentences)


def spoken_advice(text: str) -> str:
    """Clean advice for TTS without shortening it, so recipes stay intact.

    Punctuation is kept (commas, semicolons, line breaks) so the TTS layer can
    decide where to put short and long pauses.
    """
    if not text or not text.strip():
        return ""

    cleaned = _clean_for_speech(text).strip()
    if cleaned and cleaned[-1].isalnum():
        cleaned += "."
    return cleaned
