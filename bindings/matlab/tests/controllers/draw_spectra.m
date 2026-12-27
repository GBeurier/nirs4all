function text = draw_spectra(chart)
lines = chart.panels(1).series(1).y;
text = sprintf('<svg><text>%d spectra</text></svg>', size(lines, 1));
end
