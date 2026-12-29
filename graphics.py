"""
Module to implement simple graphics operations

"""

from pathlib import Path

import pygame


class Graphics:
    def __init__(self):
        # --- Initialize pygame ---
        self.screen = None
        self.WIDTH, self.HEIGHT = 600, 600  # window size


        # --- Other ---
        self.textures = {}

    def get_screen(self) -> pygame.Surface:
        """
        :return: screen instance on which visualization happens
        """
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Sim world")

        return self.screen

    def get_texture(self, texture_path: str):
        """
        Returns pygame texture if such file exist,
        otherwise returns tuple(255, 255, 255) used as an error texture
        :param texture_path - string with name of a texture file with its extension
        """
        if not texture_path or Path(texture_path).name != texture_path:
            raise ValueError("Expected a texture file name")
        if texture_path not in self.textures:
            try:
                path = Path(__file__).resolve().parent / "textures" / texture_path
                image = pygame.image.load(path)
                self.textures[texture_path] = image.convert_alpha() if pygame.display.get_surface() else image
            except (OSError, pygame.error):
                print(F"texture file {texture_path} could not be found")
                self.textures[texture_path] = (255, 255, 255)
        return self.textures[texture_path]


graphics = Graphics()
