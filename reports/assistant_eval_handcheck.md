# Assistant evaluation: 15 answers checked by hand

Each (sentence, cited paper) pair, the LLM judge's verdict, and the hand verdict (reports/assistant_eval_handcheck.json).

Checked by: 15 answers hand-checked by the AI assistant, 5 of them (R01, R03, R06, R10, R13) independently verified by the author, agreement 5/5.

## R01: Which specific management approach and case studies are discussed alongside landscape ecology principles in natural resource management?

Source paper P11477: Tactical monitoring of landscapes.

Answer:

> - **Management Approach**: Adaptive management is discussed alongside landscape ecology principles for natural resource management [P11477].
> - **Case Studies**: Specific case studies and areas mentioned include Fort McCoy, Huron River, Karner blue, Chesapeake Bay, northern spotted owl, Bachman's sparrow, and brook trout [P11477].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | **Management Approach**: Adaptive management is discussed alongside landscape ecology principles for natural resource management [P11477]. | P11477 | supported | supported - 'adaptive management' is a key phrase of the text |
| 2 | **Case Studies**: Specific case studies and areas mentioned include Fort McCoy, Huron River, Karner blue, Chesapeake Bay, northern spotted owl, Bachman's sparrow, and brook trout [P11477]. | P11477 | supported | partially - the names are key words; the abstract does not say they are case studies |

P11477 abstract: To achieve sustainable resource management, it is essential to obtain insightful guidance from emerging disciplines such as landscape ecology. This text addresses the links between landscape ecology and natural resource management, discussing these links in the context of various landscape types, diverse sets of resources, and broad ranges of management issues. A large number of landscape ecology concepts, principles, and methods are introduced. Critical reviews of past management practices and a number of case studies are presented. The text provides many guidelines for managing natural resources from a landscape perspective and offers useful suggestions for landscape ecologists to carry out research relevant to natural resource management. Key words and phrases landscape ecology, Fort McCoy, adaptive management, edge effects, metapopulation, watershed, Huron River, Conservation Biology

## R02: In information visualization, how many problems highlight issues from a user-centered perspective?

Source paper P4852: Top 10 Unsolved Information Visualization Problems

Answer:

> Based on the top 10 unsolved problems in information visualization, the first three problems highlight issues from a user-centered perspective [P4852].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | Based on the top 10 unsolved problems in information visualization, the first three problems highlight issues from a user-centered perspective [P4852]. | P4852 | supported | supported  |

P4852 abstract: The top 10 unsolved problems list described in this article is a revised and extended version of information visualization problems. These problems are not necessarily imposed by technical barriers, rather, they are problems that might hinder the growth of information visualization as a field. The first three problems highlight issues from a user-centered perspective. The fifth, sixth, and seventh problems are technical challenges in nature. The last three are the ones that need tackling at the disciplinary level. The author broadly defines information visualization as visual representations of the semantics, or meaning, of information. In contrast to scientific visualization, information visualization typically deals with nonnumeric, nonspatial, and high-dimensional data.

## R03: In the robust real-time object detection framework, what new image representation is introduced to allow features to be computed very quickly?

Source paper P2808: Robust Real-time Object Detection

Answer:

> The robust real-time object detection framework introduces a new image representation called the "Integral Image" [P2808][P8196][P988]. This representation allows the features used by the detector to be computed very quickly [P2808][P8196][P988].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | The robust real-time object detection framework introduces a new image representation called the "Integral Image" [P2808][P8196][P988]. | P2808 | supported | supported - same Viola-Jones sentence in all three abstracts |
| 1 | The robust real-time object detection framework introduces a new image representation called the "Integral Image" [P2808][P8196][P988]. | P8196 | supported | supported - same Viola-Jones sentence in all three abstracts |
| 1 | The robust real-time object detection framework introduces a new image representation called the "Integral Image" [P2808][P8196][P988]. | P988 | supported | supported - same Viola-Jones sentence in all three abstracts |
| 2 | This representation allows the features used by the detector to be computed very quickly [P2808][P8196][P988]. | P2808 | supported | supported - same Viola-Jones sentence in all three abstracts |
| 2 | This representation allows the features used by the detector to be computed very quickly [P2808][P8196][P988]. | P8196 | supported | supported - same Viola-Jones sentence in all three abstracts |
| 2 | This representation allows the features used by the detector to be computed very quickly [P2808][P8196][P988]. | P988 | supported | supported - same Viola-Jones sentence in all three abstracts |

P988 abstract: This paper describes a machine learning approach for visual object detection which is capable of processing images extremely rapidly and achieving high detection rates. This work is distinguished by three key contributions. The first is the introduction of a new image representation called the "Integral Image" which allows the features used by our detector to be computed very quickly. The second is a learning algorithm, based on AdaBoost, which selects a small number of critical visual features from a larger set and yields extremely efficient classifiers[5]. The third contribution is a method for combining increasingly more complex classifiers in a "cascade" which allows background regions of the image to be quickly discarded while spending more computation on promising object-like regions. The cascade can be viewed as an object specific focus-of-attention mechanism which unlike previous

P2808 abstract: This paper describes a visual object detection framework that is capable of processing images extremely rapidly while achieving high detection rates. There are three key contributions. The first is the introduction of a new image representation called the "Integral Image " which allows the features used by our detector to be computed very quickly. The second is a learning algorithm, based on AdaBoost, which selects a small number of critical visual features and yields extremely efficient classifiers [6]. The third contribution is a method for combining classifiers in a "cascade " which allows background regions of the image to be quickly discarded while spending more computation on promising object-like regions. A set of experiments in the domain of face detection are presented. The system yields face detection performace comparable to the best previous systems [18, 13, 16, 12, 1]. Imple

P8196 abstract: This paper describes a face detection framework that is capable of processing images extremely rapidly while achieving high detection rates. There are three key contributions. The first is the introduction of a new image representation called the “Integral Image” which allows the features used by our detector to be computed very quickly. The second is a simple and efficient classifier which is built using the AdaBoost learning algorithm (Freund and Schapire, 1995) to select a small number of critical visual features from a very large set of potential features. The third contribution is a method for combining classifiers in a “cascade” which allows background regions of the image to be quickly discarded while spending more computation on promising face-like regions. A set of experiments in the domain of face detection is presented. The system yields face detection performance comparable t

## R04: In deep belief nets, what type of priors are used to eliminate explaining away effects during inference?

Source paper P8712: A fast learning algorithm for deep belief nets.

Answer:

> In deep belief nets, **"complementary priors"** are used to eliminate the explaining-away effects that make inference difficult in densely-connected belief networks with many hidden layers [P8712].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | In deep belief nets, **"complementary priors"** are used to eliminate the explaining-away effects that make inference difficult in densely-connected belief networks with many hidden layers [P8712]. | P8712 | supported | supported  |

P8712 abstract: We show how to use “complementary priors ” to eliminate the explaining away effects that make inference difficult in densely-connected belief nets that have many hidden layers. Using complementary priors, we derive a fast, greedy algorithm that can learn deep, directed belief networks one layer at a time, provided the top two layers form an undirected associative memory. The fast, greedy algorithm is used to initialize a slower learning procedure that fine-tunes the weights using a contrastive version of the wake-sleep algorithm. After fine-tuning, a network with three hidden layers forms a very good generative model of the joint distribution of handwritten digit images and their labels. This generative model gives better digit classification than the best discriminative learning algorithms. The low-dimensional manifolds on which the digits lie are modelled by long ravines in the free-en

## R05: In macaque neocortex simulations, what do functional networks recovered from long windows of neural activity largely overlap with?

Source paper P12005: Network structure of cerebral cortex shapes functional connectivity on multiple time scales

Answer:

> In macaque neocortex simulations, functional networks recovered from long windows of neural activity (minutes) largely overlap with the underlying structural network [P12005].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | In macaque neocortex simulations, functional networks recovered from long windows of neural activity (minutes) largely overlap with the underlying structural network [P12005]. | P12005 | supported | supported  |

P12005 abstract: Neuronal dynamics unfolding within the cerebral cortex exhibit complex spatial and temporal patterns even in the absence of external input. Here we use a computational approach in an attempt to relate these features of spontaneous cortical dynamics to the underlying anatomical connectivity. Simulating nonlinear neuronal dynamics on a network that captures the large-scale interregional connections of macaque neocortex, and applying information theoretic measures to identify functional networks, we find structure–function relations at multiple temporal scales. Functional networks recovered from long windows of neural activity (minutes) largely overlap with the underlying structural network. As a result, hubs in these long-run functional networks correspond to structural hubs. In contrast, significant fluctuations in functional topology are observed across the sequence of networks recovered

## R06: In multi-label classification, by how much can conditional random field models improve subset classification error when multi-labels are sparse?

Source paper P9063: Collective Multi-Label Classification

Answer:

> When multi-labels are sparse, multi-label conditional random field models can improve subset classification error by as much as 40% [P9063].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | When multi-labels are sparse, multi-label conditional random field models can improve subset classification error by as much as 40% [P9063]. | P9063 | supported | supported  |

P9063 abstract: Common approaches to multi-label classification learn independent classifiers for each category, and employ ranking or thresholding schemes for classification. Because they do not exploit dependen- cies between labels, such techniques are only well-suited to prob- lems in which categories are independent. However, in many do- mains labels are highly interdependent. This paper explores multi- label conditional random field (CRF) classification models that di- rectly parameterize label co-occurrences in multi-label classifica- tion. Experiments show that the models outperform their single- label counterparts on standard text corpora. Even when multi- labels are sparse, the models improve subset classification error by as much as 40%.

## R07: In the in silico two-hybrid system, what forms the basis for detecting physically interacting protein pairs?

Source paper P7770: In silico two-hybrid system for the selection of physically interacting protein pairs.

Answer:

> The in silico two-hybrid system (i2h) detects physically interacting protein pairs on the basis of the study of correlated mutations in multiple sequence alignments [P7770].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | The in silico two-hybrid system (i2h) detects physically interacting protein pairs on the basis of the study of correlated mutations in multiple sequence alignments [P7770]. | P7770 | None | supported  |

P7770 abstract: Deciphering the interaction links between proteins has become one of the main tasks of experimental and bioinformatic methodologies. Reconstruction of complex networks of interactions in simple cellular systems by integrating predicted interaction networks with available experimental data is becoming one of the most demanding needs in the postgenomic era. On the basis of the study of correlated mutations in multiple sequence alignments, we propose a new method (in silico two-hybrid, i2h) that directly addresses the detection of physically interacting protein pairs and identifies the most likely sequence regions involved in the interactions. We have applied the system to several test sets, showing that it can discriminate between true and false interactions in a significant number of cases. We have also analyzed a large collection of E. coli protein pairs as a first step toward the virtua

## R08: In brain network identification using fMRI, what frequency range dominated the activity of the two main reproducible networks detected by the LSNI method?

Source paper P6652: Identification of large-scale networks in the brain using fMRI

Answer:

> The activity of the two main reproducible networks detected by the LSNI method was dominated by slow fluctuations in the frequency range of **0–0.1 Hz** [P6652].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | The activity of the two main reproducible networks detected by the LSNI method was dominated by slow fluctuations in the frequency range of **0–0.1 Hz** [P6652]. | P6652 | supported | supported - 0-0.1 Hz is stated near the end of the abstract |

P6652 abstract: Cognition is thought to result from interactions within large-scale networks of brain regions. Here, we propose a method to identify these large-scale networks using functional magnetic resonance imaging (fMRI). Regions belonging to such networks are defined as sets of strongly interacting regions, each of which showing a homogeneous temporal activity. Our method of large-scale network identification (LSNI) proceeds by first detecting functionally homogeneous regions. The networks of functional interconnections are then found by comparing the correlations among these regions against a model of the correlations in the noise.To test the LSNI method, we first evaluated its specificity and sensitivity on synthetic data sets. Then, the method was applied to four real data sets with a block-designed motor task. The LSNI method correctly recovered the regions whose temporal activity was locked 

## R09: Which programming language combines concepts from both AspectJ and feature-oriented approaches to improve variability management?

Source paper P10218: Variability management with feature-oriented programming and aspects

Answer:

> The programming language that combines concepts from both AspectJ and feature-oriented approaches to improve variability management is **Caesar** [P10218].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | The programming language that combines concepts from both AspectJ and feature-oriented approaches to improve variability management is **Caesar** [P10218]. | P10218 | None | supported  |

P10218 abstract: This paper presents an analysis of feature-oriented and aspecto-riented modularization approaches with respect to variability management as needed in the context of system families. This analysis serves two purposes. On the one hand, our analysis of the weaknesses of feature-oriented approaches (FOAs for short) emphasizes the importance of crosscutting modularity as supported by the aspect-oriented concepts of pointcut and advice. On the other hand, by pointing out some of AspectJ’s weaknesses and by demonstrating how Caesar, a language which combines concepts from both AspectJ and FOAs, is more effective in this context, we also demonstrate the power of appropriate support for layer modules.

## R10: From what perspective does the newly introduced information retrieval book approach the field?

Source paper P2216: Modern Information Retrieval

Answer:

> Newly introduced information retrieval books approach the field from a rigorous computer science perspective, focusing on the underlying technology, systems, and algorithms rather than user-centered aspects [P2216][P5267].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | Newly introduced information retrieval books approach the field from a rigorous computer science perspective, focusing on the underlying technology, systems, and algorithms rather than user-centered aspects [P2216][P5267]. | P2216 | None | partially - P2216 says new IR books exist but this one takes the CS view; 'systems and algorithms' is not in P2216 |
| 1 | Newly introduced information retrieval books approach the field from a rigorous computer science perspective, focusing on the underlying technology, systems, and algorithms rather than user-centered aspects [P2216][P5267]. | P5267 | None | supported - review: computer science tradition, system and algorithms, less user-centred |

P2216 abstract: Information retrieval (IR) has changed considerably in the last years with the expansion of the Web (World Wide Web) and the advent of modern and inexpensive graphical user interfaces and mass storage devices. As a result, traditional IR textbooks have become quite out-of-date which has led to the introduction of new IR books recently. Nevertheless, we believe that there is still great need of a book that approaches the field in a rigorous and complete way from a computer-science perspective (in opposition to a user-centered perspective). This book is an effort to partially fulfill this gap and should be useful for a first course on information retrieval as well as for a graduate course on the topic. The book

P5267 abstract: ntroduction to Information Retrieval. Christopher D. Manning, Prabhakar Raghavan, and Hinrich Schütze. New York: Cambridge University Press, 2008. 482 pp. 60.00 (hardcover). (ISBN 978-0-521-86571-5). Information retrieval (IR) has moved from a rather arcane specialization in computer and information science curricula to one of the central, if not the central, technology for information access in the modern world. The core role of search in enabling people to make use of the vast ocean of information embodied in the Web is widely recognized, used, and appreciated by an ever-increasing percentage of the world's population. In Introduction to Information Retrieval, Manning, Raghavan, and Schütze have produced a comprehensive and comprehensible introduction to underlying technology of information retrieval that is sure to become a standard text for introductory courses in the field. The book

## R11: In online social spaces, which types of reputation information do users find most valuable when selecting chat partners?

Source paper P6584: Finding others online: reputation systems for social online spaces

Answer:

> When selecting chat partners in online social spaces, users find the following types of reputation information most valuable:
> 
> * **Similarity to the user:** Users place high value on finding partners who share similar characteristics [P6584].
> * **Ratings from friends:** Recommendations and ratings originating from the user's own friends are among the most valued pieces of reputation information [P6584].
> * **Contextual utility:** The perceived usefulness of specific reputation information changes depending on the context in which it is used (such as social chat versus games or newsgroups) [P6584].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 2 | **Similarity to the user:** Users place high value on finding partners who share similar characteristics [P6584]. | P6584 | None | supported  |
| 3 | **Ratings from friends:** Recommendations and ratings originating from the user's own friends are among the most valued pieces of reputation information [P6584]. | P6584 | None | supported  |
| 4 | **Contextual utility:** The perceived usefulness of specific reputation information changes depending on the context in which it is used (such as social chat versus games or newsgroups) [P6584]. | P6584 | None | supported  |

P6584 abstract: In this paper, we examine what types of reputation information users find valuable when selecting someone to interact with in online environments. In an online experiment, we asked users to imagine that they were looking for a partner for a social chat. We found that similarity to the user and ratings from the user's friends were the most valuable pieces of reputation information when selecting chat partners. The context in which reputations were used (social chat, game or newsgroup) affected the self-reported utility of the pieces of reputation information

## R12: In the Younger Next Year lifestyle program, what percentage of normal aging problems can be postponed?

Source paper P13714: Younger Next Year: Live Strong, Fit, and Sexy—Until You're 80 and Beyond

Answer:

> In the *Younger Next Year* program, the lifestyle and rules (such as exercising six days a week, not eating junk food, and staying committed to others) can put off **70%** of the normal problems of aging, such as weakness, sore joints, and bad balance [P13714].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | In the *Younger Next Year* program, the lifestyle and rules (such as exercising six days a week, not eating junk food, and staying committed to others) can put off **70%** of the normal problems of aging, such as weakness, sore joints, and bad balance [P13714]. | P13714 | None | supported - source is a book blurb; 70% and Harry's Rules are stated |

P13714 abstract: "I have lost 50 pounds over the last nine months by eating less, moving more, and changing the way I think. I am 62 and look better and feel better and have more energy than in the last 15 years."—Ron T. " I read the wisdom put forth by Chris and Harry . . . [and] my next physical blew my doctor away. I am 74 and in better shape than when I was 50."—Jack S. "Not a week goes by that I do not utter a silent prayer of thanks that Younger Next Year came into my life. You guys are saving the world one body at a time."—T. G. Announcing the paperback edition of Younger Next Year, the New York Times, USA Today, Wall Street Journal, and Publishers Weekly bestseller, co-written by one of the country’s most prominent internists, Dr. Henry "Harry" Lodge, and his star patient, the 73-year-old Chris Crowley. These are the books that show us how to turn back our biological clocks—how to put off 70% of 

## R13: In the Protein-Protein Docking Benchmark 2.0, how many total unbound-unbound test cases are included?

Source paper P3772: Protein-Protein Docking Benchmark 2.0: an update.

Answer:

> The Protein-Protein Docking Benchmark 2.0 includes a total of 72 unbound-unbound test cases (consisting of 52 rigid-body cases, 13 medium-difficulty cases, and 7 high-difficulty cases) [P3772].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | The Protein-Protein Docking Benchmark 2.0 includes a total of 72 unbound-unbound test cases (consisting of 52 rigid-body cases, 13 medium-difficulty cases, and 7 high-difficulty cases) [P3772]. | P3772 | None | supported - 72 = 52 + 13 + 7, all stated |

P3772 abstract: We present a new version of the Protein-Protein Docking Benchmark, reconstructed from the bottom up to include more complexes, particularly focusing on more unbound-unbound test cases. SCOP (Structural Classification of Proteins) was used to assess redundancy between the complexes in this version. The new benchmark consists of 72 unbound-unbound cases, with 52 rigid-body cases, 13 medium-difficulty cases, and 7 high-difficulty cases with substantial conformational change. In addition, we retained 12 antibody-antigen test cases with the antibody structure in the bound form. The new benchmark provides a platform for evaluating the progress of docking methods on a wide variety of targets. The new version of the benchmark is available to the public at http://zlab.bu.edu/benchmark2.

## R14: What alternative model of emotion do cultural, social, and interactional critiques of cognition introduce to affective computing?

Source paper P6317: Affect: from information to interaction

Answer:

> Drawing on cultural, social, and interactional critiques of cognition, these critiques introduce an alternative model of **emotion as interaction** [P6317][P10857]. 
> 
> Instead of viewing emotion as discrete, internal units of information that can be objectively measured, sensed, and transmitted, this model defines emotion as:
> * Dynamic [P6317][P10857]
> * Culturally mediated [P6317][P10857]
> * Socially constructed and experienced [P6317][P10857]

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | Drawing on cultural, social, and interactional critiques of cognition, these critiques introduce an alternative model of **emotion as interaction** [P6317][P10857]. | P6317 | None | supported - both abstracts give the same model |
| 1 | Drawing on cultural, social, and interactional critiques of cognition, these critiques introduce an alternative model of **emotion as interaction** [P6317][P10857]. | P10857 | None | supported - both abstracts give the same model |
| 3 | Dynamic [P6317][P10857] | P6317 | None | supported - both abstracts give the same model |
| 3 | Dynamic [P6317][P10857] | P10857 | None | supported - both abstracts give the same model |
| 4 | Culturally mediated [P6317][P10857] | P6317 | None | supported - both abstracts give the same model |
| 4 | Culturally mediated [P6317][P10857] | P10857 | None | supported - both abstracts give the same model |
| 5 | Socially constructed and experienced [P6317][P10857] | P6317 | None | supported - both abstracts give the same model |
| 5 | Socially constructed and experienced [P6317][P10857] | P10857 | None | supported - both abstracts give the same model |

P6317 abstract: While affective computing explicitly challenges the primacy of rationality in cognitivist accounts of human activity, at a deeper level it relies on and reproduces the same information-processing model of cognition. In affective computing, affect is often seen as another kind of information - discrete units or states internal to an individual that can be transmitted in a loss-free manner from people to computational systems and back. Drawing on cultural, social, and interactional critiques of cognition which have arisen in HCI, we introduce and explore an alternative model of emotion as interaction: dynamic, culturally mediated, and socially constructed and experienced. This model leads to new goals for the design and evaluation of affective systems - instead of sensing and transmitting emotion, systems should support human users in understanding, interpreting, and experiencing emotion i

P10857 abstract: How we design and evaluate for emotions depends crucially on what we take emotions to be. In affective computing, affect is often taken to be another kind of information—discrete units or states internal to an individual that can be transmitted in a loss-free manner from people to computational systems and back. While affective computing explicitly challenges the primacy of rationality in cognitivist accounts of human activity, at a deeper level it often relies on and reproduces the same information-processing model of cognition. Drawing on cultural, social, and interactional critiques of cognition which have arisen in human–computer interaction (HCI), as well as anthropological and historical accounts of emotion, we explore an alternative perspective on emotion as interaction: dynamic, culturally mediated, and socially constructed and experienced. We demonstrate how this model leads to 

## R15: In web-based collaborative authoring environments, how does the degree of post-production editorial control affect the language of the documents?

Source paper P880: Collaborative Authoring on the Web: A Genre Analysis of Online Encyclopedias

Answer:

> The greater the degree of post-production editorial control afforded by a web-based collaborative authoring system, the more formal and standardized the language of the documents becomes, resembling traditional print encyclopedias [P880].

| # | sentence | paper | judge | hand |
|---|---|---|---|---|
| 1 | The greater the degree of post-production editorial control afforded by a web-based collaborative authoring system, the more formal and standardized the language of the documents becomes, resembling traditional print encyclopedias [P880]. | P880 | None | supported  |

P880 abstract: This paper presents the results of a genre analysis of two web-based collaborative authoring environments, Wikipedia and Everything2, both of which are intended as repositories of encyclopedic knowledge and are open to contributions from the public. Using corpus linguistic methods and factor analysis of word counts for features of formality and informality, we show that the greater the degree of post-production editorial control afforded by the system, the more formal and standardized the language of the collaboratively-authored documents becomes, analogous to that found in traditional print encyclopedias. Paradoxically, users who faithfully appropriate such systems create homogeneous entries, at odds with the goal of open-access authoring environments to create diverse content. The findings shed light on how users, acting through mechanisms provided by the system, can shape (or not) fea
