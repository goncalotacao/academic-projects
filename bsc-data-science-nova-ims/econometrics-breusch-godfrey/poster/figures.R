library(ggplot2)
d <- readRDS("final_plot_data.rds")  # saved from the simulation chunk of simulation.Rmd
navy <- "#1d3557"; blue <- "#2f6fa3"
base <- theme_minimal(base_size = 15, base_family = "Helvetica Neue") +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        axis.title = element_text(color = navy, face = "bold"),
        axis.text = element_text(color = "#333333"),
        legend.title = element_text(color = navy, face = "bold"),
        plot.margin = margin(6, 10, 6, 6))
p1 <- ggplot(d, aes(factor(sample_size), factor(rho), fill = power)) +
  geom_tile(color = "white", linewidth = 1.2) +
  geom_text(aes(label = scales::percent(power, accuracy = 1)),
            color = ifelse(d$power > 0.5, "white", navy), size = 5.2, fontface = "bold") +
  scale_fill_gradientn(colors = c("#eef4fa", "#7fb0d8", "#1d3557"), limits = c(0, 1),
                       labels = scales::percent, guide = guide_colourbar(barheight = 8)) +
  labs(x = "Sample size (n)", y = "Autocorrelation (\u03c1)", fill = "Rejection\nrate") +
  base + theme(panel.grid = element_blank())
ggsave("fig1.png", p1, width = 7.2, height = 4.6, dpi = 300, bg = "white")
p2 <- ggplot(d, aes(factor(sample_size), power, color = factor(rho), group = rho)) +
  geom_hline(yintercept = 0.05, linetype = "dashed", color = "grey55", linewidth = 0.6) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 3.6, stroke = 1.4, fill = "white", shape = 21) +
  annotate("text", x = 2.5, y = 0.1, label = "5% nominal size", color = "grey40", size = 3.8, hjust = 0.5) +
  scale_color_manual(values = c("0" = "#6c757d", "0.2" = "#7fb0d8", "0.5" = "#2f6fa3", "0.8" = "#1d3557"),
                     labels = c("0 (size)", "0.2", "0.5", "0.8")) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  labs(x = "Sample size (n)", y = "Rejection rate", color = "Autocorrelation (\u03c1)") +
  base + theme(legend.position = "top")
ggsave("fig2.png", p2, width = 7.2, height = 4.6, dpi = 300, bg = "white")
